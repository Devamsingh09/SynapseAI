# SynapseAI

An AI assistant that picks the right tool for a question, checks whether it has found enough to answer, and streams the reply as it is written. It runs on the web and on Android, with text and voice.

**[Open the live app](https://synapse-ai-orcin.vercel.app)** · **[Download the Android app](https://github.com/Devamsingh09/SynapseAI/releases/download/android-latest/SynapseAI.apk)**

## Features

- **Tool-using agent.** A LangGraph agent chooses from 10 tools: web search, PDF search, weather, stocks, currency conversion, Wikipedia, GitHub search, IP location, calculator, and date and time.
- **Evidence check.** When a tool fails, a question has several parts, or several tools were used, a small model looks for what is still missing before the agent answers.
- **Live streaming.** Replies appear as they are generated, and you can stop one midway and keep the partial answer.
- **Filtered web search.** Results are cleaned, split into passages, scored for relevance and de-duplicated, so the model only reads the useful parts.
- **Conversation memory.** Chats are saved per user, and every message is kept. The model sees the recent ones, short facts about the user, and older messages that match the question.
- **Voice mode.** Talk to the assistant and interrupt it as you would a person. The server works out when you have finished speaking. It tells a real interruption apart from "hmm" or a cough. It adjusts its answers to the tone of your voice. See [backend/voice/README.md](backend/voice/README.md).
- **File uploads.** Ask about a PDF, a Word document or an image.
- **Accounts.** Email and password login, with email verification by code or link, and password reset.

## Architecture

![SynapseAI architecture: the browser and Android app connect through Vercel to a FastAPI backend on AWS EC2. The backend runs a LangGraph agent that uses Groq models, 10 tools, SQLite and FAISS, and streams the answer back.](docs/architecture.png)

1. You send a message from the browser or the Android app.
2. Vercel serves the React app and forwards API calls to the backend over HTTPS.
3. FastAPI checks your login and that the chat belongs to you, then starts the agent.
4. The chat model answers directly or calls a tool. If the results may be incomplete, the evidence check tells the model what is missing.
5. The answer streams back using Server-Sent Events.

### How the agent works

![How the SynapseAI agent works: the chat model answers or calls one of 10 tools. After each tool result the agent returns to the model, runs an evidence check, or is forced to give a final answer when the limit is reached. Older messages then move to long-term memory.](docs/agent-architecture.png)

The agent always finishes. Each turn allows at most 2 evidence checks and 4 tool results; after that, a model with no tools attached has to write the final answer. See [docs/ADAPTIVE_LOOP.md](docs/ADAPTIVE_LOOP.md) for the full design.

## Tech stack

| Part | Built with |
|---|---|
| Frontend | React 18, hosted on Vercel |
| Backend | Python, FastAPI, hosted on AWS EC2 with Docker and Caddy |
| Agent | LangGraph and LangChain |
| Models (on Groq) | `gpt-oss-120b` for answers, `gpt-oss-20b` for checks and remembering facts, Qwen as backup and for images |
| Search | Tavily for the web; FAISS and MiniLM embeddings for the PDF |
| Storage | SQLite |
| Login | bcrypt passwords and a JWT in an HttpOnly cookie |
| Voice | Silero VAD in the browser; Smart Turn and SenseVoiceSmall on the server (ONNX Runtime, CPU); WebSocket; edge-tts |
| Android | Java WebView app, built by GitHub Actions |

## Run it locally

You need Python 3.11 or newer, Node.js 20 or newer, [Git LFS](https://git-lfs.com), and free API keys from [Groq](https://console.groq.com) and [Tavily](https://tavily.com). The commands below are for Windows PowerShell.

### 1. Get the code

```powershell
git clone https://github.com/Devamsingh09/SynapseAI.git
cd SynapseAI
git lfs install
git lfs pull
```

The PDF search index is stored in Git LFS. Without `git lfs pull`, the backend fails to start with an `UnpicklingError`.

### 2. Start the backend

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
```

Edit `backend/.env`:

| Setting | What to enter |
|---|---|
| `GROQ_API_KEY` | Your Groq key |
| `TAVILY_API_KEY` | Your Tavily key |
| `JWT_SECRET` | A long random value. Generate one with `python -c "import secrets; print(secrets.token_hex(32))"` |
| `RESEND_API_KEY` | Leave it empty, so emails are printed in the terminal instead of sent |
| `GITHUB_TOKEN` | Leave it empty, or enter your own token for higher GitHub search limits |

Then start the server:

```powershell
uvicorn main:app --reload
```

The first start downloads the embedding model, so it takes longer. When it is ready, http://localhost:8000/health shows `"ok": true`.

### 3. Start the frontend

In a second terminal, from the `SynapseAI` folder:

```powershell
"REACT_APP_API_URL=http://localhost:8000" | Out-File -Encoding ascii .env
npm install
npm start
```

Open http://localhost:3000 and create an account. The 6-digit verification code appears in the backend terminal, inside the printed email.

## Tests

```powershell
cd backend
.\.venv\Scripts\Activate.ps1
python -m pytest -q
```

The suite has 197 tests. They cover:

- the agent loop and its limits, and stopping a reply;
- web search filtering;
- login codes, chat titles, feedback and email sending;
- the voice layer: turn endings, interruptions, tone and the WebSocket checks.

## Project structure

```
SynapseAI/
├── src/                 React app
├── public/              Static files for the React app
├── backend/             FastAPI server, agent, tools and tests
│   ├── main.py              API routes
│   ├── chatbot_backend.py   Agent graph and models
│   ├── memory.py            Long-term memory: all messages, search, facts
│   ├── adaptive_loop.py     Evidence check and its limits
│   ├── tools.py             The agent's tools
│   ├── web_search_service.py   Web search filtering
│   ├── auth.py              Accounts and login
│   └── voice/               Voice layer: turn-taking, interruptions, tone
├── android/             Android app
├── deploy/aws/          Docker and Caddy setup for EC2
├── docs/                Design notes and the architecture image
├── streamlit_legacy/    Older Streamlit interface, no longer used
└── vercel.json          Forwards API calls to the backend
```

## Deployment

- **Backend:** follow [deploy/aws/README.md](deploy/aws/README.md) to run it on an EC2 server.
- **Frontend:** Vercel redeploys it on every push to `main`. Set the backend address in [vercel.json](vercel.json).
- **Android:** GitHub Actions builds a new APK when `android/` changes. See [android/README.md](android/README.md).

## Current limits

- PDF search covers one built-in document, a chapter on data science ethics. Text from files you upload is added to the chat instead of the search index.
- The backend runs as a single server process. Running several would need a shared database such as Postgres, and Redis for locks and stop signals.
- Voice mode takes about 2 to 2.5 seconds from the end of your question to the first spoken word, mostly for the language model and edge-tts. Speech recognition uses the browser's Web Speech API, which in Chrome sends audio to Google. Phones and the Android app use a simpler turn-by-turn voice mode.

## Credits

- [SenseVoiceSmall](https://github.com/FunAudioLLM/SenseVoice) by FunAudioLLM / Alibaba Tongyi Lab, used under the [FunASR Model Open Source License Agreement](https://github.com/modelscope/FunASR/blob/main/MODEL_LICENSE).
- [Smart Turn v3](https://github.com/pipecat-ai/smart-turn) by Pipecat, BSD-2-Clause.
- [Silero VAD](https://github.com/snakers4/silero-vad), MIT, through [@ricky0123/vad-web](https://github.com/ricky0123/vad).

## Author

Built by Devam Singh · [GitHub](https://github.com/Devamsingh09)
