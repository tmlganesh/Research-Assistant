# Research Paper AI Assistant

Ever struggled to understand complex research papers or wanted to have a conversation with academic documents? This application solves exactly that problem. Upload any research paper (PDF or text), and our AI will analyze it and let you ask questions about it naturally, just like chatting with the author.

## What This App Does

Think of it as your personal research assistant that never gets tired. Here's how it works:

1. **Upload Your Paper**: Drag and drop any PDF research paper or text document
2. **AI Analysis**: The system automatically reads through the entire document and creates a comprehensive overview
3. **Ask Questions**: Chat naturally about the paper - ask about methodology, findings, implications, or anything else
4. **Get Smart Answers**: Receive detailed responses with exact citations from the source document
5. **Explore Further**: Keep asking follow-up questions to dive deeper into the research

The magic happens through something called Retrieval-Augmented Generation (RAG) - the AI doesn't just guess answers, it actually searches through your document to find relevant sections and bases its responses on real content.

## Key Features

- **Smart Document Processing**: Automatically extracts and organizes content from PDFs and text files
- **Instant Overview Generation**: Get a summary of what the paper is about before you even ask
- **Natural Conversations**: Ask questions in plain English, no special commands needed
- **Source Citations**: Every answer shows you exactly where in the document the information came from
- **Beautiful Interface**: Clean, modern design inspired by ChatGPT with smooth animations

## How It Works Behind the Scenes

The application uses several AI services working together:

- **Document Processing**: Converts your PDFs into searchable text chunks
- **Smart Embeddings**: Uses HuggingFace AI to understand the meaning of text (not just keywords)
- **Vector Search**: Stores document chunks in Qdrant Cloud database for lightning-fast semantic search
- **AI Conversation**: Powered by Claude-3-Sonnet through OpenRouter API for intelligent responses
- **Modern Interface**: Pure HTML/CSS/JavaScript frontend that feels like ChatGPT

When you ask a question, the system searches through all document chunks to find the most relevant ones, then feeds those to the AI along with your question to generate an accurate, source-backed answer.

## Getting Started

### What You Need

- Python 3.8+ (the programming language this runs on)
- Three free API accounts (don't worry, they're all free to start):
  - **HuggingFace**: For text understanding (embeddings)
  - **Qdrant Cloud**: For document storage and search
  - **OpenRouter**: For AI conversations

### Step 1: Get Your API Keys

1. **HuggingFace Account** (free):
   - Go to https://huggingface.co/
   - Create account → Profile → Access Tokens → New Token
   - Copy your token

2. **Qdrant Cloud** (free):
   - Go to https://cloud.qdrant.io/
   - Create account → Create Cluster (free tier)
   - Copy your URL and API key

3. **OpenRouter Account** (free credits):
   - Go to https://openrouter.ai/
   - Create account → Keys → Create Key
   - Copy your API key

### Step 2: Download and Setup

```bash
# Download the project
git clone <repository-url>
cd ResearchAI

# Install Python packages
cd backend
pip install -r requirements.txt
cd ../frontend  
pip install requests
```

### Step 3: Add Your API Keys

Create a file called `.env` in the `backend` folder and add your keys:

```env
HF_API_TOKEN=your_huggingface_token_here
QDRANT_API_KEY=your_qdrant_api_key_here
QDRANT_URL=https://your-cluster-url.qdrant.io:6333
OPENROUTER_API_KEY=your_openrouter_api_key_here
```

### Step 4: Start the Application

You need to run two parts of the app - the backend (handles AI processing) and frontend (the web interface).

**Open two terminal windows:**

**Terminal 1 (Backend):**
```bash
cd backend
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

**Terminal 2 (Frontend):**
```bash
cd frontend
python server.py
```

**Or use the shortcuts:**
- Windows: Double-click `start.bat`
- Mac/Linux: Run `./start.sh`

### Step 5: Open and Use

1. Open your browser and go to **http://localhost:3000**
2. You'll see a clean ChatGPT-like interface
3. Upload a research paper (PDF or text file)
4. Wait for the AI analysis (you'll see a nice thinking animation)
5. Start asking questions about your document!

## Using the App

### First Time: Upload a Paper
1. Drag and drop any PDF research paper onto the upload area
2. Or click to browse and select a file from your computer
3. Hit the "Analyze Document" button
4. Watch the AI work - you'll see step-by-step thinking animations showing what it's doing
5. After a minute or two, you'll get a comprehensive overview of what the paper is about

### Start Asking Questions
Once your document is processed, you can ask anything:

**Good starter questions:**
- "What is this paper about?"
- "What's the main contribution?"
- "How did they conduct their research?"
- "What were the key findings?"
- "What are the limitations?"
- "How does this relate to [other topic]?"

**The AI will:**
- Give you detailed, accurate answers
- Show you exactly which parts of the document it used
- Include relevance scores so you know how confident it is
- Let you ask unlimited follow-up questions

### Pro Tips
- You can ask for explanations in simple terms: "Explain this methodology like I'm a beginner"
- Request comparisons: "How does this approach differ from traditional methods?"
- Ask for summaries: "Give me the key takeaways in bullet points"
- Dive deep: "What are the implications of these findings for future research?"

## For Developers

If you want to modify or extend the application:

### Project Structure
```
ResearchAI/
├── backend/           # Python FastAPI server
│   ├── app/
│   │   ├── main.py           # Main API endpoints
│   │   ├── config.py         # Settings and configuration
│   │   └── services/         # AI services (embeddings, vector store, LLM)
│   └── requirements.txt      # Python dependencies
├── frontend/          # Web interface
│   ├── index.html           # Main web page
│   └── server.py           # Simple file server
└── README.md         # This file
```

### Development Commands

**Start backend in development mode:**
```bash
cd backend
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

**Test the API directly:**
```bash
# Check if backend is running
curl http://localhost:8000/health

# Upload a document via API
curl -X POST "http://localhost:8000/ingest" -F "file=@paper.pdf"

# Ask a question via API  
curl -X POST "http://localhost:8000/query" \
  -H "Content-Type: application/json" \
  -d '{"query": "What is this about?", "top_k": 5}'
```

**View API documentation:**
Visit http://localhost:8000/docs for interactive API documentation.

## Customization

You can modify the behavior by editing `backend/app/config.py`:

- **Embedding Model**: Currently uses sentence-transformers/all-MiniLM-L6-v2 (good balance of speed and quality)
- **AI Model**: Uses Claude-3-Sonnet (excellent for academic content)
- **Chunk Size**: Documents are split into 1000-character pieces with 100-character overlap
- **Upload Limits**: Supports files up to 200MB
- **File Types**: PDF and plain text files

## Docker Deployment (Optional)

If you prefer using Docker containers:

```bash
# Build and run everything with one command
docker-compose up --build

# Or run in background
docker-compose up -d --build

# Stop everything
docker-compose down
```

## Troubleshooting

**App won't start?**
- Make sure you have Python 3.8+ installed
- Check that all API keys are correctly added to the `.env` file
- Ensure you're running both backend AND frontend servers

**Document upload fails?**
- Check your API keys have credits/quota remaining
- Make sure your internet connection is working
- Try with a smaller PDF file first

**AI responses seem wrong?**
- The AI is only as good as the document you upload
- Try asking more specific questions
- Check if your document uploaded completely

**Still having issues?**
- Check the terminal windows for error messages
- Visit http://localhost:8000/docs to test the API directly
- Make sure ports 3000 and 8000 aren't being used by other apps

## What Makes This Different

Unlike generic chatbots, this app is specifically designed for research papers:

- **Document-Grounded**: Every answer is based on your actual document, not general knowledge
- **Academic Focus**: Understands research terminology, methodology, and academic writing styles  
- **Source Transparency**: Shows you exactly where each answer comes from
- **No Hallucination**: Won't make up information not in your document
- **Conversation Memory**: Maintains context throughout your discussion

## Technical Details

**Built with modern AI technology:**
- HuggingFace transformers for semantic text understanding
- Qdrant vector database for lightning-fast similarity search
- Claude-3-Sonnet for human-like conversation
- FastAPI for robust backend architecture
- Pure HTML/CSS/JS for a responsive interface

**Why these choices?**
- **HuggingFace**: Industry standard for text embeddings, highly accurate
- **Qdrant**: Designed for AI applications, handles millions of vectors efficiently
- **Claude-3-Sonnet**: Excels at academic and technical content
- **No frameworks**: Simple, fast, and easy to modify

## Quick Start Commands

Ready to try it? Just copy and paste:

```bash
# Terminal 1 - Start the AI backend
cd backend
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

# Terminal 2 - Start the web interface  
cd frontend
python server.py

# Then open: http://localhost:3000
```

That's it! Upload a research paper and start asking questions. The AI will analyze your document and let you explore it through natural conversation.

Perfect for students, researchers, journalists, or anyone who needs to quickly understand complex academic papers.
