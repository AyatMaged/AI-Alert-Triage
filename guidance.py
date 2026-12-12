"""Security guidance (response playbooks) for the alert-triage system.

For every classified alert this module answers: "what do I do now?"

Two layers:
  1. DISPOSITION playbook - what to do for each of the 7 classes
     (malicious, suspicious, unknown, misconfiguration, expected_admin,
     authorised_testing, benign), covering Critical / High / Medium / Low.
  2. EVENT-TYPE hints - extra, specific checks chosen from the alert text
     (e.g. credential theft, cloud data download, log tampering...).

It is plain Python with no ML dependency, so it can be tested and edited by
anyone on the team. To change advice, edit the dictionaries below.

NOTE: this is decision support for a human analyst, not an automatic
responder. Containment steps should follow your organisation's own policy.
"""
import re

# --------------------------------------------------------------------------
# 1) Playbook per disposition
# --------------------------------------------------------------------------
PLAYBOOKS = {
    "malicious": {
        "priority": "Critical",
        "title": "Likely attack - respond now",
        "respond_within": "Start immediately; contain within 15 minutes",
        "goal": "Stop the attacker, limit damage, keep evidence.",
        "immediate": [
            "Open an incident and tell the incident-response lead / on-call now. Do not wait for more proof.",
            "Isolate the affected host or workload from the network (EDR isolate, security-group quarantine, or unplug). Do NOT power it off - memory evidence is lost.",
            "Disable or lock the account / service account / access key involved, and revoke its active sessions and tokens.",
            "Preserve evidence: export the alert, related logs and a memory/disk snapshot before anyone cleans anything.",
        ],
        "investigate": [
            "Build a timeline: first suspicious event -> this alert -> now.",
            "Find the entry point (phishing, stolen credential, exposed service, vulnerable app).",
            "Scope it: search for the same user, host, IP, file hash and command on other systems.",
            "Check what data or systems the attacker reached (files read, objects downloaded, hosts logged into).",
        ],
        "resolve": [
            "Eradicate: remove malware and persistence (new accounts, scheduled tasks, startup entries, extra MFA devices).",
            "Reset passwords and rotate every secret, key and token the account or host could reach.",
            "Rebuild from a known-good image if the host cannot be trusted; restore data from clean backups.",
            "Patch or close the entry point before reconnecting anything.",
        ],
        "escalate_to": "Incident response lead -> CISO / management; legal and privacy team if personal data may be affected.",
        "do_not": [
            "Do not reboot, wipe or reimage before evidence is collected.",
            "Do not alert the affected user over a channel the attacker may be reading.",
            "Do not close the alert until scope is confirmed.",
        ],
        "close_when": [
            "Attacker access removed and verified (no new activity for the agreed watch period).",
            "Post-incident review written with root cause and lessons learned.",
        ],
        "reply_template": (
            "Hello {name}, our security team detected activity related to your account/system that looks "
            "malicious. As a precaution we have restricted access. Please do not use or restart the affected "
            "device, and do not delete anything. We will contact you shortly through a verified channel. "
            "- Security Team"
        ),
    },
    "suspicious": {
        "priority": "High",
        "title": "Suspicious - investigate quickly",
        "respond_within": "Start within 1 hour",
        "goal": "Decide fast whether this is an attack, and be ready to escalate.",
        "immediate": [
            "Assign an analyst now and set a time limit for the decision (for example 60 minutes).",
            "Check whether the same user, host or IP has other alerts in the last 24-72 hours.",
            "If the account looks at risk, add extra monitoring or force a re-authentication.",
        ],
        "investigate": [
            "Ask: is this normal for this user, host and time of day? Compare with their usual behaviour.",
            "Look for a matching change ticket, maintenance window or project that explains it.",
            "Contact the owner of the asset or account and ask them directly (use a known phone/chat, not a reply to the alert).",
            "Check threat intelligence for the IP, domain, file hash or tool involved.",
        ],
        "resolve": [
            "If confirmed malicious -> reclassify as Critical and follow the Malicious playbook.",
            "If explained -> record the reason and the evidence, then close or downgrade.",
            "If still unclear after the time limit -> escalate to a senior analyst rather than leaving it open.",
        ],
        "escalate_to": "Senior analyst / SOC lead if not explained within the time limit or if a second related alert appears.",
        "do_not": [
            "Do not dismiss it just because the model confidence is high or low - verify with evidence.",
            "Do not take disruptive action (account deletion, shutdown) before checking with the owner, unless there is active damage.",
        ],
        "close_when": [
            "A documented explanation exists, OR the alert was escalated to incident response.",
        ],
        "reply_template": (
            "Hello {name}, we noticed an activity on {asset} that we want to verify. "
            "Did you or your team perform this action: {event}? Please reply within 1 hour with yes/no "
            "and the reason. If you did not do it, tell us immediately and do not change anything. - Security Team"
        ),
    },
    "unknown": {
        "priority": "Medium",
        "title": "Not enough evidence - analyst must decide",
        "respond_within": "Within 4 hours (same business day)",
        "goal": "Find the missing facts. Never close an unknown alert as safe by default.",
        "immediate": [
            "Mark it 'needs analyst review' and assign an owner.",
            "List exactly what is missing (logs gap, unknown user, no context) - the alert text usually says it.",
        ],
        "investigate": [
            "Recover the missing evidence: check other log sources, the SIEM, EDR, cloud audit logs, proxy and DNS logs.",
            "If logs were lost, check why (collection gap, agent stopped, retention) - a gap can itself be a warning sign.",
            "Ask the owner of the asset or the person named in the alert what happened.",
            "Look for related alerts on the same host or account.",
        ],
        "resolve": [
            "When evidence is found, reclassify the alert (malicious / suspicious / benign / etc.) and follow that playbook.",
            "If evidence cannot be recovered, document that and treat the asset with extra monitoring for a few days.",
            "Fix the logging gap so the same blind spot does not repeat.",
        ],
        "escalate_to": "SOC lead if it is not resolved in one shift, or if the asset is critical.",
        "do_not": [
            "Do not auto-close it as benign.",
            "Do not assume the worst either - collect facts first.",
        ],
        "close_when": [
            "It has been reclassified with evidence, or the missing data is confirmed unrecoverable and the risk is accepted by the SOC lead.",
        ],
        "reply_template": (
            "Hello {name}, we are reviewing an event on {asset} and need some information to understand it: "
            "{event}. Could you tell us whether this was expected, who did it, and why? "
            "Please reply today. - Security Team"
        ),
    },
    "misconfiguration": {
        "priority": "Medium",
        "title": "Misconfiguration - fix the setting",
        "respond_within": "Within 1 business day (sooner if the system is internet-facing)",
        "goal": "Close the security gap and prevent it from coming back.",
        "immediate": [
            "Identify the owner of the system and open a ticket with the exact setting that is wrong.",
            "Check whether anyone has already abused the weakness (look at access logs since the change).",
        ],
        "investigate": [
            "Find when and who changed the setting, and whether it was an approved change.",
            "Check how exposed it is: internet-facing? sensitive data? many users affected?",
        ],
        "resolve": [
            "Restore the secure setting (least privilege, correct firewall rule, logging enabled, etc.).",
            "Verify the fix by re-testing and confirming the alert no longer fires.",
            "Add a guardrail so it cannot recur: policy-as-code, config baseline, change approval, or a drift alert.",
        ],
        "escalate_to": "System owner / IT operations; escalate to Suspicious if there is evidence someone used the gap.",
        "do_not": [
            "Do not just close the alert - the risk stays until the setting is fixed.",
        ],
        "close_when": [
            "Setting corrected and verified, owner confirmed, prevention step recorded.",
        ],
        "reply_template": (
            "Hello {name}, our monitoring found a security setting on {asset} that is not configured safely: "
            "{event}. Please correct it by {deadline} (see ticket {ticket}). Tell us if you need help or if "
            "this setting is needed for a business reason. - Security Team"
        ),
    },
    "expected_admin": {
        "priority": "Low",
        "title": "Expected admin activity - confirm and close",
        "respond_within": "Within 1-2 business days",
        "goal": "Confirm it was a real, approved admin task, then close with a note.",
        "immediate": [
            "Match it to a change ticket, maintenance window or known admin task.",
        ],
        "investigate": [
            "Confirm the person who did it is authorised and was using their normal account and device.",
            "Check the action stayed inside what was approved (no extra accounts, hosts or data).",
        ],
        "resolve": [
            "Close with a note: ticket number, who approved, what was checked.",
            "If the same activity keeps appearing, add a documented allow-rule or suppression so it stops creating noise.",
        ],
        "escalate_to": "Reclassify as Suspicious if no matching approval exists, or the action went beyond the approval.",
        "do_not": [
            "Do not accept 'it's an admin' without a ticket or confirmation - attackers also use admin accounts.",
        ],
        "close_when": [
            "A matching approval is recorded in the closing note.",
        ],
        "reply_template": (
            "Hello {name}, we saw this admin activity on {asset}: {event}. Please confirm the change ticket "
            "number so we can close the alert. Thank you. - Security Team"
        ),
    },
    "authorised_testing": {
        "priority": "Low",
        "title": "Approved security test - verify scope and close",
        "respond_within": "Within 1-2 business days",
        "goal": "Make sure the test is real and stayed in scope, then close.",
        "immediate": [
            "Find the test authorisation (ticket, contract, rules of engagement) and the testers' contact.",
        ],
        "investigate": [
            "Check that the date, time window, source IPs and target systems match the approval.",
            "Check nothing outside the agreed targets was touched.",
        ],
        "resolve": [
            "Close with a note: test name, approver, time window.",
            "Ask the test team to share findings so the detections can be improved.",
            "Remove any test accounts, tools or access left behind after the test ends.",
        ],
        "escalate_to": "Treat as Suspicious or Malicious if activity is outside the approved window or scope - real attackers can claim to be testers.",
        "do_not": [
            "Do not trust a claim of 'we are testing' without written approval.",
        ],
        "close_when": [
            "Approval found and activity confirmed in scope; leftovers cleaned up.",
        ],
        "reply_template": (
            "Hello {name}, we saw activity that matches a security test: {event}. Please confirm the test "
            "reference and window so we can close the alert. If the test has finished, please remove any "
            "test accounts or tools. - Security Team"
        ),
    },
    "benign": {
        "priority": "Low",
        "title": "Harmless - close",
        "respond_within": "Routine queue (no urgency)",
        "goal": "Close quickly and use the case to cut future noise.",
        "immediate": [
            "Read the alert once to be sure nothing in the evidence contradicts the 'benign' label.",
        ],
        "investigate": [
            "Only if the confidence is low or the evidence is short: check the user and host for other alerts.",
        ],
        "resolve": [
            "Close with a short note.",
            "If this type of alert is always benign, tune the detection rule or add a documented exception.",
        ],
        "escalate_to": "Nobody, unless something in the evidence looks wrong - then reclassify.",
        "do_not": [
            "Do not spend investigation time here; keep it for higher priorities.",
        ],
        "close_when": [
            "Closed with a note. Re-open if a related alert appears later.",
        ],
        "reply_template": (
            "Hello {name}, the alert about {event} was reviewed and no action is needed. "
            "Thank you for your help. - Security Team"
        ),
    },
}

DEFAULT_PLAYBOOK = {
    "priority": "Medium",
    "title": "Unrecognised class - analyst review",
    "respond_within": "Within 4 hours",
    "goal": "A person should decide.",
    "immediate": ["Send this alert to an analyst for manual review."],
    "investigate": ["Collect more evidence before deciding."],
    "resolve": ["Classify manually and follow the matching playbook."],
    "escalate_to": "SOC lead",
    "do_not": ["Do not auto-close."],
    "close_when": ["An analyst has classified it."],
    "reply_template": "Hello {name}, we are reviewing: {event}. - Security Team",
}

# --------------------------------------------------------------------------
# 2) Event-type hints (matched against the alert text)
#    Each family: regex of keywords -> what to check, and what to do if it
#    turns out to be an attack.
# --------------------------------------------------------------------------
EVENT_FAMILIES = [
    ("Log tampering / defence evasion",
     r"event log was cleared|audit policy|logging destination|monitoring settings|collect fewer|proxy setting|retention policy",
     ["Find who turned logging/monitoring off or changed the setting, and what happened just before.",
      "Check other sources (SIEM copy, cloud trail, EDR) for the missing time."],
     ["Re-enable logging immediately and lock the setting to admins only.",
      "Assume an attacker is hiding something - widen the investigation to that host/account."]),
    ("Ransomware / destruction",
     r"encrypted containers|deleted many files|deleted a group|deleted several storage snapshots|snapshots",
     ["Check how many files/resources/snapshots are affected and whether backups are intact.",
      "Look for a ransom note or a new unknown process."],
     ["Disconnect the host from the network at once and stop file shares reaching it.",
      "Protect backups (offline copy), then follow the Malicious playbook."]),
    ("Container / Kubernetes escape",
     r"privileged execution|container runtime socket|host filesystem|pod exec|admission policy",
     ["Check the pod/workload image, who deployed it, and whether it needs host access.",
      "Look at what the container did on the node (processes, mounts, network)."],
     ["Delete/quarantine the pod, cordon the node, rotate secrets that workload could read, and review the cluster policy."]),
    ("Credential theft / access to secrets",
     r"credential-store|process memory|namespace secret|secret versions|decrypt requests|pipeline secret|directory replication|service tickets|certificate using|session token",
     ["Check which secrets/keys/tickets were read and by which identity.",
      "Check for the same identity logging in from new places or devices afterwards."],
     ["Rotate every exposed secret, key and password; revoke sessions and tokens.",
      "For directory replication / ticket abuse, treat the domain as compromised and call incident response."]),
    ("Account takeover / authentication abuse",
     r"failed sign-ins|mfa challenges|new mfa method|password was reset|recovery workflow|access key was issued|programmatic access key|assumed a role",
     ["Check the source IP, country and device against the user's normal pattern.",
      "Check for a successful login right after the failures or challenges (password spraying / MFA fatigue)."],
     ["Force password reset and sign-out everywhere, remove unknown MFA devices and access keys, and block the source."]),
    ("Phishing / business email compromise",
     r"macro|url delivered in an email|browser extension|mailbox sent messages|mailbox rule|delegated access to a mailbox",
     ["Find the original email, its sender and every other recipient.",
      "Check the mailbox for hidden forwarding rules and delegated access."],
     ["Delete the message from all mailboxes, remove rogue rules/delegates, block sender and URL, reset the password, scan the device."]),
    ("Suspicious code execution",
     r"interpreter|powershell|script|encoded argument|temporary service|publisher signature|writable directory|new package version|serverless function",
     ["Read the command line / script content and its parent process.",
      "Check file hash and any network connection it opened."],
     ["Kill the process, isolate the host, collect the script and hash for analysis, and block the hash/domain."]),
    ("Data theft / exfiltration",
     r"downloaded many objects|large payload|external storage|external service|screen captures|clipboard|compressed files|exported the query|bulk export|removable storage|cloned several|high-entropy dns|encapsulated network|source repositories",
     ["Measure what data left (volume, sensitivity, destination).",
      "Check the destination IP/domain against threat intelligence."],
     ["Block the destination, revoke the access key or session, and involve the privacy/legal team if personal data is involved."]),
    ("Remote access / lateral movement",
     r"vpn session|ssh session|remote desktop|remote management|wmi|interactive session|winrm|remote service-control",
     ["Check the source address, time, and whether the user normally connects like this.",
      "Look at what commands/processes ran during the session."],
     ["End the session, disable the account, and check hosts it connected to next."]),
    ("Privilege escalation / permission changes",
     r"additional permissions|elevated permissions|additional account scopes|additional cluster|consent|policy granting|federation setting|privileged local group|role binding|elevated command",
     ["Who granted the permission and was there an approval?",
      "What did the identity do with the new rights?"],
     ["Remove the extra permission, review everything done with it, and rotate the identity's credentials."]),
    ("Persistence (attacker staying in)",
     r"unit file|launch agent|logon-start|startup profile|startup|new execution step|local user account was created|kernel driver|library from an application-local|scheduled task|recurring job|started service|registered",
     ["Look for the new item (service, task, account, driver, startup entry) and who created it.",
      "Check its file hash and what it runs."],
     ["Remove the persistence item, then reset the account and look for other copies on nearby hosts."]),
    ("Web attack",
     r"injection detection|http requests contained",
     ["Check the target URL, source IP and whether the request got a successful response.",
      "Look for follow-up requests, new files or database errors."],
     ["Block the source at the WAF, patch/fix the vulnerable input handling, and check the database/app for tampering."]),
    ("Network scanning / reconnaissance / spoofing",
     r"multiple service ports|icmp echo|zone transfer|dhcp offers|address mapping|burst of api requests",
     ["Identify the source (internal or external) and whether it is an approved scanner.",
      "Check what it touched and whether anything responded."],
     ["Block the source at the firewall/switch port; for rogue DHCP/ARP, find and disconnect the device."]),
    ("Cloud / infrastructure abuse",
     r"compute instances|container image|registry|tenant|storage bucket|dns record|certificate was replaced|region with little prior|launched multiple",
     ["Check who created the resources or changed the record and from where.",
      "Look for cost spikes, unknown regions, or unknown images."],
     ["Stop/delete the unauthorised resources, rotate the cloud keys involved, and restore the original DNS/certificate."]),
    ("Exposure / configuration change",
     r"table definition|firewall rule|file share|permissions were broadened|access policy was broadened|ingress rule|runtime configuration|directory tree",
     ["Check who changed it, whether it was approved, and who can now reach it."],
     ["Roll back to the approved setting and review access logs since the change."]),
]

_ASSET = re.compile(r"\b[A-Z]+-ASSET-[0-9a-f]+\b")
_EVENT = re.compile(r"recorded that (.*?)\.(?:\s|$)", re.S)

GENERIC_HINT = (
    "General event",
    ["Read the evidence sentences of the alert and note: who, what, where, when.",
     "Look for other alerts on the same user, host or IP."],
    ["Follow the steps in the playbook above."],
)


def match_event_family(text):
    """Return (name, checks, if_attack) for the alert text."""
    ev = _EVENT.search(text or "")
    # the event phrase is the most reliable signal; fall back to the whole text
    for t in ((ev.group(1) if ev else ""), text or ""):
        t = t.lower()
        for name, pattern, checks, attack in EVENT_FAMILIES:
            if re.search(pattern, t):
                return name, checks, attack
    return GENERIC_HINT


# --------------------------------------------------------------------------
# 3) Public API
# --------------------------------------------------------------------------

def _facts(text):
    asset = _ASSET.search(text or "")
    event = _EVENT.search(text or "")
    return {
        "name": "colleague",
        "asset": asset.group(0) if asset else "the system",
        "event": event.group(1).strip() if event else "the activity in the alert",
        "deadline": "[date]",
        "ticket": "[ticket id]",
    }


def get_guidance(label, text="", needs_review=False, confidence=None, second_label=None):
    """Build the full guidance for one classified alert.

    label        disposition predicted by the model
    text         raw alert text (used for event-specific hints and the reply)
    needs_review True when confidence is low or label is 'unknown'
    second_label runner-up class (shown when the model is unsure)
    """
    pb = PLAYBOOKS.get(label, DEFAULT_PLAYBOOK)
    fam_name, checks, if_attack = match_event_family(text)
    facts = _facts(text)

    verify_first = []
    if needs_review:
        verify_first = [
            "The model is not sure. Verify this alert yourself before acting - do not treat the label as final.",
            "Read the evidence in the alert and confirm which class fits best.",
        ]
        if second_label and second_label in PLAYBOOKS and second_label != label:
            sp = PLAYBOOKS[second_label]
            verify_first.append(
                f"The second most likely class is '{second_label}' ({sp['priority']}). "
                f"If you cannot rule it out, prepare for that playbook too."
            )
        # when unsure between a harmless and a dangerous class, lean safe
        if PLAYBOOKS.get(second_label, {}).get("priority") in ("Critical", "High") and pb["priority"] in ("Low", "Medium"):
            verify_first.append("The runner-up is a high-risk class - treat it as High priority until proven otherwise.")

    return {
        "label": label,
        "priority": pb["priority"],
        "title": pb["title"],
        "respond_within": pb["respond_within"],
        "goal": pb["goal"],
        "verify_first": verify_first,
        "immediate": list(pb["immediate"]),
        "investigate": list(pb["investigate"]),
        "event_type": fam_name,
        "event_checks": list(checks),
        "if_confirmed_attack": list(if_attack),
        "resolve": list(pb["resolve"]),
        "escalate_to": pb["escalate_to"],
        "do_not": list(pb["do_not"]),
        "close_when": list(pb["close_when"]),
        "reply": pb["reply_template"].format(**facts),
    }


def guidance_to_text(g):
    """Plain-text version (for CSV export, tickets, e-mail)."""
    def block(title, items):
        return f"{title}\n" + "\n".join(f"  {i}. {s}" for i, s in enumerate(items, 1)) + "\n" if items else ""

    parts = [
        f"{g['priority'].upper()} - {g['title']}  ({g['label']})",
        f"Respond: {g['respond_within']}",
        f"Goal: {g['goal']}\n",
        block("VERIFY FIRST", g["verify_first"]),
        block("DO NOW", g["immediate"]),
        block("INVESTIGATE", g["investigate"]),
        block(f"EVENT-SPECIFIC CHECKS ({g['event_type']})", g["event_checks"]),
        block("IF IT IS A REAL ATTACK", g["if_confirmed_attack"]),
        block("RESOLVE", g["resolve"]),
        f"ESCALATE TO: {g['escalate_to']}\n",
        block("DO NOT", g["do_not"]),
        block("CLOSE WHEN", g["close_when"]),
        "MESSAGE TO THE PERSON WHO RAISED THE ALERT\n  " + g["reply"],
    ]
    return "\n".join(p for p in parts if p)


def short_guidance(label):
    """One-line next step (used in batch tables)."""
    pb = PLAYBOOKS.get(label, DEFAULT_PLAYBOOK)
    return f"{pb['immediate'][0]}  [{pb['respond_within']}]"
