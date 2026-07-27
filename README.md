# 💬 WhatsAppInsight | Whatsapp Chat Analytics

A **production-ready Streamlit dashboard** for deep analysis of exported
WhatsApp chats — supports Android & iOS exports, 12-hour and 24-hour
timestamps, Hinglish stop words, emojis, and PDF report generation.

---

## ✨ Features

| Category | Feature |
|----------|---------|
| **Statistics** | Total messages, words, media, links |
| **Derived metrics** | Avg messages/day, longest streak, response time, peak hour |
| **Timelines** | Monthly & daily message count charts |
| **Activity maps** | Most active day-of-week & month |
| **Heatmap** | Hour × day-of-week activity heatmap |
| **Text analysis** | Word cloud, top-20 words (Hinglish stop words applied) |
| **Emoji analysis** | Frequency table + pie chart |
| **User analysis** | Busy-user bar chart, side-by-side user comparison table |
| **Link analysis** | Top shared domains table |
| **Growth** | Month-over-month growth percentage |
| **Export** | Download summary as **CSV** or full **PDF report** |

---

## 🖥 Requirements

- Python **3.10** or later
- pip ≥ 23

---

## 🚀 Installation

### 1. Clone the repository

```bash
git clone https://github.com/your-username/whatsapp-chat-analysis.git
cd whatsapp-chat-analysis
```

### 2. Create and activate a virtual environment

**Windows (PowerShell)**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS / Linux**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

> `reportlab` is **optional** — the PDF download button falls back to CSV
> automatically if it is not installed.

---

## ▶ Running the app

```bash
streamlit run app.py
```

The app opens in your default browser at `http://localhost:8501`.

---

## 📤 How to export a WhatsApp chat

### Android
1. Open the chat you want to analyse
2. Tap ⋮ (three dots) → **More** → **Export chat**
3. Choose **Without media**
4. Share / save the `.txt` file

### iPhone (iOS)
1. Open the chat
2. Tap the contact / group name at the top
3. Scroll down → **Export Chat**
4. Choose **Without Media**
5. Save the `.txt` file

---

## 📂 Project structure

```
whatsapp-chat-analysis-main/
│
├── app.py                # Streamlit UI — all pages and charts
├── helper.py             # Analytics functions (stats, timelines, NLP, PDF)
├── preprocessor.py       # WhatsApp export parser (Android + iOS regex)
├── stop_hinglish.txt     # Hinglish stop-word list (1 000+ words)
├── requirements.txt      # Pinned Python dependencies
└── README.md
```

---

## 🌐 Supported export formats

| Format | Example line |
|--------|-------------|
| Android 24-h | `01/01/2024, 14:30 - Alice: hello` |
| Android 12-h | `1/1/24, 2:30 pm - Bob: hi` |
| iOS bracket 24-h | `[01/01/2024, 14:30:00] Alice: hello` |
| iOS bracket 12-h | `[1/1/24, 2:30:00 AM] Bob: hi` |
| iOS narrow-space AM/PM | `[1/1/24, 2:30:00\u202fAM] Bob: hi` |
| Multi-line message | continuation line appended automatically |
| System notification | `Messages and calls are end-to-end encrypted.` |
| Group notification | `Alice added Bob` |

---

## 🛠 Troubleshooting

| Problem | Solution |
|---------|---------|
| "No valid WhatsApp messages detected" | Make sure you uploaded a WhatsApp `.txt` export, not a screenshot or other document |
| "File could not be decoded" | Re-export the chat — some very old exports use unusual encodings |
| PDF download returns a CSV | Install `reportlab`: `pip install reportlab>=4.0.0` |
| Word cloud is empty | The messages may consist only of stop words or media attachments |
| Charts show "No data" for a user | The selected user may have no messages in the chosen date range |
| App crashes on import | Run `pip install -r requirements.txt` inside your virtual environment |

---

## 🏗 Architecture notes

- **`preprocessor.py`** — Two regex patterns cover both bracket (iOS) and plain
  (Android) header formats. Unicode narrow no-break space (`\u202f`) in AM/PM
  tokens is normalised *after* header matching to avoid corrupting the regex.
  Multi-line messages are stitched back together. Timestamps are parsed with
  `python-dateutil` with both day-first and month-first fallbacks.

- **`helper.py`** — All analytics are vectorised using pandas string/groupby
  methods. The stop-word set is loaded once via `@lru_cache`. Emoji extraction
  uses the `emoji.emoji_list()` API (emoji ≥ 2.0). Every function returns a
  safe default on empty data — nothing crashes the UI.

- **`app.py`** — Parse result, and PDF bytes are cached with
  `@st.cache_data` so page re-renders are instant. Every chart helper guards
  against empty data. matplotlib figures are always closed after rendering.

---

## 📄 License

MIT — feel free to use, modify, and distribute.
