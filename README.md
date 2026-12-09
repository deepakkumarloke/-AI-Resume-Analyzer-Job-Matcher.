<div align="center">

# 📄 AI Resume Analyzer & Job Matcher

**Find out how an applicant tracking system reads your resume, and which roles you fit best.**

![Python](https://img.shields.io/badge/python-3.10%2B-blue?logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/flask-3.x-black?logo=flask)
![scikit-learn](https://img.shields.io/badge/scikit--learn-TF--IDF-orange?logo=scikitlearn&logoColor=white)
![Transformers](https://img.shields.io/badge/sentence--transformers-MiniLM-yellow)
![Docker](https://img.shields.io/badge/docker-ready-2496ED?logo=docker&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-green)
![Tests](https://github.com/YOUR-USERNAME/resume-analyzer/actions/workflows/tests.yml/badge.svg)

</div>

---

## ✨ Overview

Most resumes are screened by software before a human reads them. This project simulates that first pass.
Upload a resume (or paste the text) and the app gives you:

- an **ATS-style score out of 100** with a specific fix for every weak area,
- an **inventory of your skills**, grouped by category,
- a **ranked list of matching jobs**, showing which skills you have and which you're missing,
- an optional **match score against any job description** you paste in,
- **weak bullet detection**, with optional **AI rewrites** powered by Claude.

> 📸 *Add a screenshot here: save it as `docs/screenshot.png` and use `![Screenshot](docs/screenshot.png)`.*

## 🚀 Features

| Feature | What it does |
|---|---|
| **Multi-format parsing** | Reads PDF, DOCX and TXT files, or pasted text |
| **ATS scoring** | Six weighted checks totalling 100 points, each with a clear fix |
| **Skill extraction** | 80+ skills across 7 categories, with aliases (`js` → JavaScript, `k8s` → Kubernetes) |
| **Semantic job matching** | Sentence embeddings (MiniLM) with automatic TF-IDF fallback |
| **Job description comparison** | Paste any posting and see your match plus missing skills |
| **Weak bullet detection** | Flags vague bullets such as "Responsible for…" or bullets with no impact |
| **AI rewrites (optional)** | Claude rewrites weak bullets and never invents numbers: it leaves `[X%]` placeholders |
| **PDF report** | One click to print or save the results as a PDF |
| **Dark mode and responsive UI** | Works on phones and follows your system theme |

## 🧠 How it works

```mermaid
flowchart LR
    A[Resume<br/>PDF / DOCX / TXT] --> B[Text extraction]
    B --> C[Skill extraction]
    B --> D[ATS checks]
    B --> E[Embeddings or TF-IDF]
    C --> F[Skill overlap]
    E --> G[Semantic similarity]
    F --> H[Match score]
    G --> H
    H --> I[Ranked jobs]
    D --> J[Score and fixes]
    B --> K[Weak bullet finder] --> L[Claude rewrites<br/>optional]
```

**Match score** = `0.6 × semantic similarity + 0.4 × skill overlap`

Semantic similarity uses `all-MiniLM-L6-v2` when `sentence-transformers` is installed. Otherwise it uses TF-IDF cosine similarity (rescaled to a comparable range).

**ATS score breakdown**

| Check | Points | What is checked |
|---|:--:|---|
| Contact details | 15 | Email, phone, LinkedIn or GitHub link |
| Standard sections | 20 | Summary, experience, education, skills, projects |
| Length | 15 | 300–900 words is ideal |
| Action verbs | 15 | Strong verbs like *built, led, reduced, launched* |
| Quantified impact | 20 | Numbers, percentages and measurable results |
| Skills coverage | 15 | Number of recognised skills |

> The score is rule-based guidance. Real ATS products differ, so treat it as a checklist, not a verdict.

## 🏁 Quick start

```bash
git clone https://github.com/YOUR-USERNAME/resume-analyzer.git
cd resume-analyzer

python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt

python app.py                     # open http://127.0.0.1:5000
```

`sentence-transformers` is a large install (the model is about 90 MB). If you skip it, matching falls back to TF-IDF automatically.

### 🐳 Docker

```bash
cp .env.example .env
docker compose up --build         # open http://localhost:5000
```

Set `SEMANTIC: "1"` in `docker-compose.yml` for embedding-based matching (larger image).

### 🤖 Enable AI rewrites (optional)

```bash
pip install anthropic
export ANTHROPIC_API_KEY=your_key      # Windows: set ANTHROPIC_API_KEY=your_key
```

| Variable | Purpose | Default |
|---|---|---|
| `ANTHROPIC_API_KEY` | Enables the "Suggest rewrites" button | unset (feature off) |
| `CLAUDE_MODEL` | Model used for rewrites | `claude-sonnet-5-5` |
| `FLASK_DEBUG` | Set to `1` for debug mode | off |

## 🔌 API

**`POST /api/analyze`** (multipart form)

| Field | Required | Description |
|---|:--:|---|
| `resume` | one of | PDF, DOCX or TXT file (max 5 MB) |
| `resume_text` | one of | Plain resume text |
| `job_description` | no | Posting to compare against |

Returns `analysis` (score, checks), `skills`, `matches`, `weak_bullets`, `engine`, `llm_enabled`, and `jd_match` when a description was sent.

```bash
curl -F "resume=@my_resume.pdf" -F "job_description=Python ML engineer with PyTorch" \
     http://127.0.0.1:5000/api/analyze
```

**`POST /api/rewrite`** (JSON: `{"bullets": [...], "job_description": "..."}`) returns `{"rewrites": [...]}`. Requires an API key.

## 📁 Project structure

```
resume-analyzer/
├── app.py                    # Flask app and routes
├── analyzer/
│   ├── parser.py             # PDF / DOCX / TXT text extraction
│   ├── skills.py             # Skill taxonomy and extraction
│   ├── scoring.py            # ATS checks and scoring
│   ├── matcher.py            # Semantic + skill-overlap matching
│   └── rewrite.py            # Weak bullets and Claude rewrites
├── data/jobs.json            # Sample job postings
├── templates/index.html      # Web UI
├── static/                   # CSS and JavaScript
├── tests/test_app.py         # Pytest suite
├── Dockerfile, docker-compose.yml
└── .github/workflows/        # CI
```

## 🛠 Customize

- **Add skills:** edit the `SKILLS` dictionary in `analyzer/skills.py`.
- **Add jobs:** append entries to `data/jobs.json` (`title`, `company`, `location`, `description`, `skills`).
- **Tune scoring:** change the point weights in `analyzer/scoring.py`, or the 0.6 / 0.4 blend in `analyzer/matcher.py`.

## ✅ Testing

```bash
pytest
```

CI runs the same tests on every push and pull request.

## ⚠️ Limitations

- Scanned or image-only PDFs are not supported (no OCR). Use a text-based PDF or DOCX.
- Skill detection is dictionary-based, so skills outside the list won't be found until you add them.
- Sample jobs are static. Connect a jobs API for live postings.
- Resumes are processed in memory and not stored. If you enable AI rewrites, the selected bullets are sent to the Anthropic API.

## 🗺 Roadmap

- [ ] Live job listings through a jobs API
- [ ] OCR for scanned resumes
- [ ] Saved analyses and score history
- [ ] Export the report as a styled PDF
- [ ] Multi-language resumes

## 🤝 Contributing

Contributions are welcome. Fork the repo, create a branch, run `pytest`, and open a pull request.

## 📜 License

Released under the [MIT License](LICENSE).

---

<div align="center">If this project helped you, consider giving it a ⭐</div>
