# RAG Bot Setup Instructions

## 1. Create Environment File
Create a `.env` file in the project root with the following content:

```
# OpenAI API Configuration
OPENAI_API_KEY=your_openai_api_key_here

# Qdrant Vector Database Configuration
QDRANT_PATH=./qdrant_data
QDRANT_COLLECTION=default

# Optional: Disable symlink warnings on Windows
HF_HUB_DISABLE_SYMLINKS_WARNING=1
```

## 2. Install Dependencies
```bash
pip install -r requirements.txt
```

## 3. Set Up Vector Database (if needed)
The vector database should already exist from previous runs. If you need to rebuild it:
```bash
python build_bbc_db.py
```

## 4. Run the RAG Bot
```bash
python ragbot.py
```

## Notes
- The bot uses OpenAI's GPT-3.5-turbo model
- Vector database is stored locally in `./qdrant_data`
- The bot searches through BBC news articles to answer questions
- Make sure you have a valid OpenAI API key
