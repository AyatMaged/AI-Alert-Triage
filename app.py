"""Interactive analyst dashboard for the AI-Powered Cybersecurity Alert Triage System.

Run from the repository root:  streamlit run app.py
All model access goes through triage_pipeline.py (validation, priority, review flag).
"""
import json
from datetime import datetime
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

import guidance as gd
import triage_pipeline as tp

st.set_page_config(page_title="AI Alert Triage", page_icon="🛡️", layout="wide")

ICONS = {"Critical": "🔴", "High": "🟠", "Medium": "🟡", "Low": "🟢"}
COLORS = {"Critical": "#d62728", "High": "#ff7f0e", "Medium": "#f2c037", "Low": "#2ca02c"}
ROOT = Path(__file__).resolve().parent
SAMPLE = (
    "Ssh audit on LEGAL-ASSET-b15f847f44eda9b5 recorded that an SSH session opened and requested "
    "elevated command execution. The event references principal-17ee862a652063ef. "
    "A collection gap removed the surrounding events needed to determine the action's purpose."
)


@st.cache_resource
def get_model():
    return tp.load_model()


@st.cache_data
def load_metrics():
    with open(ROOT / "models" / "metrics.json") as f:
        return json.load(f)


def read_upload(file):
    name = file.name.lower()
    try:
        df = pd.read_csv(file) if name.endswith(".csv") else pd.read_json(file, lines=True)
    except Exception as e:  # malformed file
        st.error(f"Could not read the file: {e}")
        st.stop()
    if "text" not in df.columns:
        st.error("The file must contain a 'text' column.")
        st.stop()
    return df


def batch_frame(texts):
    results = tp.predict_many(texts)
    rows = []
    for t, r in zip(texts, results):
        if "error" in r:
            rows.append({"text": t, "prediction": "invalid", "priority": "Invalid", "confidence": None,
                         "needs_review": True, "recommended_action": r["error"], "first_step": ""})
        else:
            rows.append({"text": t, "prediction": r["label"], "priority": r["priority"],
                         "confidence": round(r["confidence"], 3), "needs_review": r["needs_review"],
                         "recommended_action": r["recommended_action"],
                         "first_step": r["guidance"]["immediate"][0]})
    df = pd.DataFrame(rows)
    rank = {p: i for i, p in enumerate(tp.PRIORITY_ORDER + ["Invalid"])}
    df = df.assign(_r=df["priority"].map(rank)).sort_values(["_r", "confidence"], ascending=[True, False])
    return df.drop(columns="_r").reset_index(drop=True)


def reporter_message(g, name=""):
    """Subject and body of the message for the person who raised the alert."""
    body = g["reply"]
    if name.strip():
        body = body.replace("Hello colleague", f"Hello {name.strip()}", 1)
    return f"[{g['priority']}] Security team update about your report", body


def reporter_section(g, key):
    """Editable message for the reporter. 'Send' records it in the Outbox (demo mode, nothing leaves the app)."""
    st.markdown("#### ✉️ Message to the person who raised the alert")
    n1, n2 = st.columns(2)
    name = n1.text_input("Reporter name (optional)", key=f"rn_{key}")
    contact = n2.text_input("Reporter e-mail or username (optional)", key=f"rc_{key}")
    subject, body = reporter_message(g, name)
    # widget keys include the reporter name so the text refreshes when the name changes
    subject = st.text_input("Subject", value=subject, key=f"rs_{key}_{name}")
    body = st.text_area("Message (edit before sending if needed)", value=body, height=170, key=f"rb_{key}_{name}")
    approved = True
    if g["verify_first"]:
        approved = st.checkbox("The model was not sure. I verified the alert and approve sending this message.",
                               key=f"ra_{key}")
    if st.button("Send message to the reporter", disabled=not approved, key=f"rsend_{key}"):
        st.session_state.setdefault("outbox", []).append({
            "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "to": contact.strip() or "(not provided)",
            "priority": g["priority"], "classification": g["label"], "subject": subject, "message": body})
        st.success("Message added to the Outbox tab (demo mode: nothing leaves the app).")


def show_guidance(g, key="g", show_event=True, can_send=False):
    """Render the response playbook for one alert."""
    st.subheader(f"{ICONS.get(g['priority'], '')} What to do: {g['title']}")
    st.write(f"**Respond:** {g['respond_within']}  \n**Goal:** {g['goal']}")
    if g["verify_first"]:
        st.warning("**Verify first**\n\n" + "\n".join(f"- {x}" for x in g["verify_first"]))
    st.markdown("**1. Do now**\n" + "\n".join(f"- {x}" for x in g["immediate"]))
    st.markdown("**2. Investigate**\n" + "\n".join(f"- {x}" for x in g["investigate"]))
    if show_event:
        st.markdown(f"**3. Checks specific to this alert type: {g['event_type']}**\n"
                    + "\n".join(f"- {x}" for x in g["event_checks"]))
        st.markdown("**4. If it turns out to be a real attack**\n" + "\n".join(f"- {x}" for x in g["if_confirmed_attack"]))
    st.markdown("**5. Resolve**\n" + "\n".join(f"- {x}" for x in g["resolve"]))
    c1, c2 = st.columns(2)
    c1.error("**Do NOT**\n\n" + "\n".join(f"- {x}" for x in g["do_not"]))
    c2.success("**Close the alert when**\n\n" + "\n".join(f"- {x}" for x in g["close_when"]))
    st.info(f"**Escalate to:** {g['escalate_to']}")
    if can_send:
        reporter_section(g, key)
    else:
        with st.expander("✉️ Ready message for the person who raised the alert"):
            st.code(g["reply"], language=None)
    st.download_button("Download guidance (.txt)", gd.guidance_to_text(g), "alert_guidance.txt", "text/plain", key=f"dl_{key}")


# model load (once) + surface version warnings instead of hiding them
try:
    get_model()
except Exception as e:
    st.error(f"Model could not be loaded: {e}\n\nRun the app from the repository root so `text_prep.py` "
             "is importable, and make sure the scikit-learn version matches requirements.txt.")
    st.stop()

st.title("🛡️ AI-Powered Cybersecurity Alert Triage")
st.caption("NLP + Machine Learning classify each alert and rank it by priority for the analyst.")
if tp.load_warnings:
    st.warning("Model loaded with warnings (check the scikit-learn version in requirements.txt): "
               + tp.load_warnings[0])

tab1, tab2, tab3, tab4, tab5 = st.tabs(["🔍 Single alert", "📂 Batch triage", "📊 Model performance", "📖 Playbooks", "📤 Outbox"])

# ---------------- Single alert ----------------
with tab1:
    text = st.text_area("Paste the alert description and evidence", value=SAMPLE, height=180)
    if st.button("Classify alert", type="primary"):
        try:
            st.session_state["single"] = {"text": text, "r": tp.predict(text)}
        except tp.InvalidAlertError as e:
            st.session_state.pop("single", None)
            st.warning(f"⚠️ {e}")

    # the result lives in session_state so the Send / Download buttons do not clear it
    if "single" in st.session_state:
        r = st.session_state["single"]["r"]
        c1, c2, c3 = st.columns(3)
        c1.metric("Classification", r["label"])
        c2.metric("Priority", r["priority"])
        c3.metric("Confidence", f"{r['confidence']:.0%}")

        if r["needs_review"]:
            st.error("🔎 Needs analyst review: low confidence or inconclusive class. "
                     "Do not treat this result as final.")
        else:
            st.success("✅ Confidence is above the review threshold.")
        st.info(f"Recommended action: {r['recommended_action']}")
        show_guidance(r["guidance"], key=f"single_{r['label']}_{abs(hash(st.session_state['single']['text'])) % 10**8}", can_send=True)
        if r["short_alert"]:
            st.caption("ℹ️ Short alert (5 sentences or fewer): the model uses the whole text instead of "
                       "the evidence sentences only, so treat the result with extra care.")

        (a, pa), (b, pb) = r["top2"]
        st.write(f"**Top two classes:** {a} ({pa:.0%}) and {b} ({pb:.0%})")
        probs = pd.DataFrame({"class": list(r["probabilities"]), "probability": list(r["probabilities"].values())})
        st.plotly_chart(
            px.bar(probs.sort_values("probability"), x="probability", y="class", orientation="h",
                   title="Class probabilities"),
            width="stretch",
        )
        st.caption(f"Confidence is the model's largest class probability and is not guaranteed to be "
                   f"calibrated. Review threshold: {tp.REVIEW_THRESHOLD:.0%}.")

# ---------------- Batch ----------------
with tab2:
    file = st.file_uploader("Upload alerts (.csv or .jsonl with a 'text' column)", type=["csv", "jsonl", "txt"])
    if file is not None:
        df = read_upload(file)
        if df.empty:
            st.warning("The file has no rows.")
            st.stop()
        res = batch_frame(df["text"].astype(str).where(df["text"].notna(), "").tolist())
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Total alerts", len(res))
        k2.metric("Critical", int((res.priority == "Critical").sum()))
        k3.metric("High", int((res.priority == "High").sum()))
        k4.metric("Needs review", int(res.needs_review.sum()))
        k5.metric("Invalid rows", int((res.priority == "Invalid").sum()))

        left, right = st.columns(2)
        order = tp.PRIORITY_ORDER
        pc = res[res.priority.isin(order)]["priority"].value_counts().reindex(order).fillna(0).reset_index()
        pc.columns = ["priority", "count"]
        left.plotly_chart(px.bar(pc, x="priority", y="count", color="priority", color_discrete_map=COLORS,
                                 title="Alerts by priority"), width="stretch")
        right.plotly_chart(px.pie(res[res.priority.isin(order)], names="prediction",
                                  title="Alerts by classification"), width="stretch")

        flt = st.multiselect("Filter by priority", order + ["Invalid"], default=["Critical", "High"])
        only_review = st.checkbox("Only alerts that need review")
        view = res[res.priority.isin(flt)] if flt else res
        view = view[view.needs_review] if only_review else view
        st.dataframe(view, width="stretch", height=400)
        if len(view):
            idx = st.selectbox("Open guidance for an alert", list(view.index),
                               format_func=lambda i: f"#{i}  {view.loc[i, 'priority']} - {view.loc[i, 'prediction']}")
            row = view.loc[idx]
            if row["prediction"] != "invalid":
                p2 = tp.predict(row["text"])
                show_guidance(p2["guidance"], key=f"batch_{idx}", can_send=True)
        st.download_button("Download results (CSV)", res.to_csv(index=False), "triage_results.csv", "text/csv")
    else:
        st.info("Upload a file to triage many alerts at once. Critical and High alerts are shown first.")

# ---------------- Metrics ----------------
with tab3:
    m = load_metrics()
    a, b, c = st.columns(3)
    a.metric("Accuracy", f"{m['accuracy']:.1%}")
    b.metric("Macro F1", f"{m['f1_macro']:.3f}")
    c.metric("Train / test size", f"{m['n_train']} / {m['n_test']}")
    st.caption(f"Data source: {m['data_source']}")
    if m["accuracy"] >= 0.999:
        st.warning(
            "⚠️ Near-perfect scores. The alerts in this dataset look template-generated, so the test set "
            "partly measures memorisation of repeated text. Do not read this as expected accuracy on real "
            "SOC data (see the leakage audit in evaluation_and_error_analysis_report.md)."
        )
    cm = pd.DataFrame(m["confusion_matrix"], index=m["labels"], columns=m["labels"])
    st.plotly_chart(px.imshow(cm, text_auto=True, color_continuous_scale="Blues",
                              labels=dict(x="Predicted", y="Actual"), title="Confusion matrix"),
                    width="stretch")

    rep = pd.DataFrame(m["report"]).T.drop(index=["accuracy"], errors="ignore")
    rep = rep.loc[[i for i in rep.index if i in m["labels"]], ["precision", "recall", "f1-score", "support"]]
    st.subheader("Per-class results")
    st.dataframe(rep.round(3), width="stretch")

    # optional Part 4 outputs: shown only if the evaluation scripts were run
    extras = [("Model comparison", ROOT / "models" / "advanced" / "comparison_table.csv"),
              ("Review threshold vs. workload", ROOT / "models" / "advanced" / "review_threshold.csv")]
    for title, path in extras:
        if path.exists():
            st.subheader(title)
            st.dataframe(pd.read_csv(path), width="stretch")
    out_dir = ROOT / "evaluation_outputs"
    if out_dir.exists():
        for img in sorted(out_dir.glob("reliability_*.png")):
            st.image(str(img), caption=img.stem)

# ---------------- Playbooks ----------------
with tab4:
    st.caption("The response guidance for every class. Edit the advice in guidance.py.")
    for label, pb in gd.PLAYBOOKS.items():
        with st.expander(f"{ICONS[pb['priority']]} {pb['priority']} - {label}: {pb['title']}"):
            g = gd.get_guidance(label)
            show_guidance(g, key=f"pb_{label}", show_event=False)

# ---------------- Outbox ----------------
with tab5:
    st.caption("Messages sent to people who raised alerts. Demo mode: messages are recorded here and are not "
               "e-mailed. The same data (to, subject, message) can later be passed to SMTP or a chat webhook.")
    outbox = st.session_state.get("outbox", [])
    if outbox:
        ob = pd.DataFrame(outbox)
        st.dataframe(ob, width="stretch")
        st.download_button("Download outbox (CSV)", ob.to_csv(index=False), "outbox.csv", "text/csv")
    else:
        st.info("No messages yet. Classify an alert and press 'Send message to the reporter'.")
