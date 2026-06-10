# Temporary test — run this to see exactly what LLM returns for failed files
import sys, requests, json
sys.path.insert(0, '/home/claude/resume_pipeline')
import pdfplumber, re

PRIORITY_KEYWORDS = [
    'name','email','phone','mobile','contact','address',
    'education','qualification','academic',
    'experience','employment','work history','career',
    'skills','technical skills','expertise','competenc',
    'project','internship','certification','certificate','course',
    'summary','objective','profile','about','research','publication',
]
TAIL_KEYWORDS = ['skill','technical skill','expertise','competenc',
    'certification','certificate','language','award','achievement','honor']

def extract(path):
    pages_text = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            words = page.extract_words(x_tolerance=3, y_tolerance=3)
            if words:
                lines = {}
                for w in words:
                    lk = round(w['top']/5)*5
                    lines.setdefault(lk,[]).append(w)
                rl = []
                for key in sorted(lines.keys()):
                    lw = sorted(lines[key], key=lambda w: w['x0'])
                    rl.append(' '.join(w['text'] for w in lw))
                pages_text.append('\n'.join(rl))
            else:
                t = page.extract_text()
                if t: pages_text.append(t)
    return '\n'.join(pages_text)

def truncate(text, max_chars=5000):
    lines = text.split('\n')
    n = len(lines)
    head_keep = set()
    include_until = 34
    for i, line in enumerate(lines):
        low = line.lower().strip()
        if any(kw in low for kw in PRIORITY_KEYWORDS):
            include_until = max(include_until, i + 10)
        if i <= include_until:
            head_keep.add(i)
        if len(head_keep)*50 > max_chars//2:
            break
    tail_keep = set()
    tail_start = max(0, n - 80)
    tail_until = -1
    for i in range(tail_start, n):
        low = lines[i].lower().strip()
        if any(kw in low for kw in TAIL_KEYWORDS):
            tail_until = i + 15
        if i <= tail_until:
            tail_keep.add(i)
    all_keep = sorted(head_keep | tail_keep)
    result = '\n'.join(lines[i] for i in all_keep).strip()
    return result if len(result) >= 500 else text[:max_chars]

# Test on Vijay (representative failed file)
fname = 'Vijay_CV4DAIICT.pdf'
raw  = extract(f'resumes/{fname}')
clean = truncate(raw)

prompt = f"""Extract resume information and return ONLY a JSON object.
Start your response with {{ and end with }}. Nothing before or after.

RESUME:
{clean}

JSON output:"""

print(f"Sending {len(clean)} chars to LLM...")
resp = requests.post(
    'http://localhost:11434/api/generate',
    json={
        "model": "llama3:latest",
        "prompt": prompt,
        "system": "You are a resume data extractor. Output ONLY raw JSON. No explanations. No markdown.",
        "stream": False,
        "options": {"temperature": 0, "num_predict": 2048}
    },
    timeout=180
)
raw_response = resp.json().get('response','')
print(f"\nLLM response ({len(raw_response)} chars):")
print(raw_response[:2000])