# ArXiv Paper Summarizer Agent

🤖 An intelligent AI agent that automatically searches, summarizes, and emails the latest arXiv papers based on your research interests.

## ✨ Features

- **🔍 Smart Paper Discovery**: Automatically fetches the latest papers from arXiv using natural language queries
- **📝 AI-Powered Summarization**: Leverages Google Gemini AI to generate concise, intelligent summaries of research abstracts
- **📧 Automated Email Delivery**: Sends summarized papers directly to your inbox
- **🧠 Autonomous Decision Making**: Uses Google GenAI's tool use feature to intelligently orchestrate the entire workflow
- **⚡ Real-time Updates**: Always gets the most recent papers with configurable result limits

## 🚀 Quick Start

### Prerequisites

- Python 3.12 or higher
- Google Gemini API key
- Poetry (for dependency management)

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/ArXivPaperSummurizerAgent.git
   cd ArXivPaperSummurizerAgent
   ```

2. **Install dependencies**
   ```bash
   poetry install
   ```

3. **Set up environment variables**
   ```bash
   cp .env.example .env
   # Edit .env and add your GEMINI_API_KEY
   ```

4. **Run the agent**
   ```bash
   poetry run python main.py
   ```

## 🔧 Configuration

### Environment Variables

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_gemini_api_key_here
```

### Getting a Gemini API Key

1. Visit [Google AI Studio](https://makersuite.google.com/app/apikey)
2. Create a new API key
3. Add it to your `.env` file

## 📖 Usage

### Basic Usage

The agent automatically:
1. Searches arXiv for papers matching your query
2. Summarizes the abstracts using AI
3. Sends the results via email

```python
from agents.search_agent import PaperFetcher
from agents.email_sender import EmailSender

# Initialize the paper fetcher
search_agent = PaperFetcher(client)
summary = search_agent.run("Search and summarize the latest arXiv articles about machine learning")

# Send summary via email
email_agent = EmailSender(client)
response = email_agent.run(summary)
```

### Customizing Queries

Modify the `user_goal` in `main.py` to search for different topics:

```python
user_goal = "Find and summarize recent papers about quantum computing"
user_goal = "Get the latest research on natural language processing"
user_goal = "Summarize recent papers about computer vision and deep learning"
```

## 🏗️ Architecture

```
ArXivPaperSummurizerAgent/
├── agents/                 # AI agent implementations
│   ├── base.py            # Base agent class
│   ├── search_agent.py    # Paper discovery and summarization
│   └── email_sender.py    # Email delivery automation
├── tools/                  # Core functionality tools
│   ├── fetcher.py         # arXiv paper fetching
│   ├── summarizer.py      # AI-powered summarization
│   └── emailer.py         # Email sending capabilities
├── prompts/                # AI prompt templates
│   ├── abstract_summary.txt
│   └── email_sender.txt
└── main.py                # Application entry point
```

## 🛠️ Dependencies

- **arxiv**: arXiv API client for paper discovery
- **google-genai**: Google Gemini AI integration
- **requests**: HTTP library for API calls
- **python-dotenv**: Environment variable management
- **poetry**: Dependency management and packaging

## 🔍 How It Works

1. **Query Processing**: The agent receives a natural language research goal
2. **Paper Discovery**: Uses the arXiv API to find relevant papers
3. **AI Summarization**: Leverages Gemini AI to create intelligent summaries
4. **Email Delivery**: Automatically sends results to your inbox
5. **Autonomous Execution**: The LLM decides when and how to use each tool

----
