"""text_prep.py — تجهيز النصوص (نفس خطوات الـ notebook بتاع Part 1 / Part 2).

الملف ده مستقل عشان المعالجة تبقى جوه الـ Pipeline المحفوظ:
app.py يقدر يدّي للموديل نص خام، وبيتعالج بنفس خطوات التدريب بالظبط.
"""
import re

# --- الإعدادات الثابتة -------------------------------------------------------
# الـ token_pattern: بيحدد إزاي الكلمات بتتقسّم (بيحتفظ بالـ apostrophe والشرطة جوه الكلمة)
TOKEN_PATTERN = r"(?u)\b\w[\w'-]*\b"

# أنماط الـ IDs العشوائية (أسماء الـ assets والـ principals) اللي هتتشال من النص
ID_PATTERNS = [r"\b[A-Z]+-ASSET-[0-9a-f]+\b", r"principal-[0-9a-f]+", r"\b[A-Z]{2,}-[0-9a-f]{6,}\b"]

# تقسيم التنبيه لجمل (بعد كل نقطة)
SENT_SPLIT = re.compile(r"(?<=\.)\s+")

# الأجزاء الضعيفة اللي مش بتفيد في التصنيف (حسب تحليل Part 1): بنستبعدها
# ونحتفظ بجمل الـ evidence بس
WEAK_BLOCKS = {"event", "context"}


# --- شيل الـ IDs -------------------------------------------------------------
def strip_ids(text):
    """بتشيل الـ IDs العشوائية من النص لأنها مالهاش علاقة بالفئة، وبتنضّف المسافات."""
    for p in ID_PATTERNS:
        text = re.sub(p, " ", text)
    return re.sub(r"\s+", " ", text).strip()


# --- توحيد شكل النص ----------------------------------------------------------
def normalize_text(text):
    """بتحوّل النص لحروف صغيرة، وتوحّد علامات الاقتباس والـ apostrophes، وتشيل المسافات الزايدة."""
    text = str(text)
    for old, new in (("\u2019", "'"), ("\u2018", "'"), ("\u201c", '"'), ("\u201d", '"')):
        text = text.replace(old, new)
    return re.sub(r"\s+", " ", text.lower()).strip()


# --- المعالجة الكاملة لتنبيه واحد --------------------------------------------
def build_model_text(raw_text):
    """من تنبيه خام لنص جاهز للموديل (من غير IDs، وجمل الـ evidence بس، وموحَّد الشكل)."""
    # 1) قسّم التنبيه لجمل
    parts = SENT_SPLIT.split(str(raw_text).strip())
    # 2) قسّمه لـ 3 أجزاء: الجملة الأولى = event، الجمل 2-5 = context، الباقي = evidence
    blocks = {
        "event": strip_ids(parts[0]) if parts else "",
        "context": strip_ids(" ".join(parts[1:5])),
        "evidence": strip_ids(" ".join(parts[5:])),
    }
    # 3) احتفظ بالأجزاء القوية بس (يعني الـ evidence)
    kept = [blocks[b] for b in ("event", "context", "evidence") if b not in WEAK_BLOCKS]
    out = normalize_text(" ".join(kept))
    # 4) لو التنبيه قصير (أقل من 6 جمل) والـ evidence طلع فاضي، استخدم النص كله بعد التنضيف
    return out if out else normalize_text(strip_ids(str(raw_text)))


def prep_texts(texts):
    """بتطبّق build_model_text على قايمة نصوص. دي اللي بيستدعيها الـ Pipeline (خطوة prep)."""
    return [build_model_text(t) for t in texts]
