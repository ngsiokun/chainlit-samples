# ==============================================================================
# RAG-based News Agent Web Interface with Chainlit
# ==============================================================================
# Web-based RAG bot that searches BBC news articles to answer questions

import chainlit as cl
from pydantic_ai import Agent, RunContext
from pydantic_ai.models.openai import OpenAIModel
from pydantic_ai.providers.openai import OpenAIProvider

from qdrant_client import QdrantClient
from llama_index.core import VectorStoreIndex, Settings
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.qdrant import QdrantVectorStore
from llama_index.core.retrievers import BaseRetriever

from typing import List
from dotenv import load_dotenv
import os
from dataclasses import dataclass

# Load environment variables
load_dotenv()

# ==============================================================================
# Language Model Configuration
# ==============================================================================
# Set up the LLM using OpenRouter (which provides access to various models)
model = OpenAIModel(
    'gpt-3.5-turbo',  # Using GPT-3.5-turbo via OpenRouter
    provider=OpenAIProvider(
        base_url='https://openrouter.ai/api/v1',  # OpenRouter API endpoint
        api_key=os.getenv("OPENAI_API_KEY"),  # OpenRouter API key from environment
    ),
)

# ==============================================================================
# Vector Database and Embedding Setup
# ==============================================================================
# Initialize Qdrant client for vector storage and similarity search
client = QdrantClient(path=os.getenv('QDRANT_PATH', './qdrant_data'))

# Configure embedding model for converting text to vectors
embed_model = HuggingFaceEmbedding(
    model_name="BAAI/bge-small-en-v1.5",
    device="cpu",  # Use CPU for Windows compatibility
    embed_batch_size=10,
)

# Global LlamaIndex settings for document processing
Settings.embed_model = embed_model
Settings.chunk_size = 512
Settings.chunk_overlap = 50

# ==============================================================================
# Vector Store and Retriever Initialization
# ==============================================================================
# Set up vector store and retriever
collection_name = os.getenv('QDRANT_COLLECTION', 'default')

if client.collection_exists(collection_name):
    # Connect to existing vector store collection
    vector_store = QdrantVectorStore(client=client, collection_name=collection_name)
    
    # Create vector index from existing collection
    index = VectorStoreIndex.from_vector_store(vector_store, embed_model=embed_model)
    
    # Create retriever to search for relevant documents
    retriever = index.as_retriever(similarity_top_k=5)
else:
    # Raise error if collection doesn't exist
    raise ValueError(f"Collection '{collection_name}' does not exist. Please run the data ingestion script first.")

# ==============================================================================
# Agent Dependencies Definition
# ==============================================================================
@dataclass
class RagDeps:
    """Dependencies for the RAG (Retrieval-Augmented Generation) agents."""
    retriever: BaseRetriever

# ==============================================================================
# PydanticAI Agent Configuration
# ==============================================================================
# Create a specialized news agent with retrieval capabilities
bbc_agent = Agent(
    model=model,
    deps_type=RagDeps,
    system_prompt=(
        'You are a news assistant that helps users find relevant news information. '
        'When users ask questions about current events, news, politics, sports, technology, '
        'business, entertainment, or any topic that would require up-to-date information, '
        'use the retriever tool to search for relevant news articles first. '
        'Base your response on the retrieved information and cite the sources when possible. '
        'If the question is not related to news or current events (like general knowledge, '
        'personal advice, or simple calculations), answer directly without using the retriever. '
    ),
)

# ==============================================================================
# Tool Function Definition
# ==============================================================================
@bbc_agent.tool
async def get_bbc_news(ctx: RunContext[RagDeps], query: str) -> List[str]:
    """Search for relevant BBC news articles based on a query.
    
    Args:
        query: A search query describing the news topic or information needed.
    
    Returns:
        List[str]: A list of relevant news article excerpts that match the search query.
    """
    # Use the retriever to find relevant documents based on the query
    results = ctx.deps.retriever.retrieve(query)
    
    # Extract text content from retrieved documents
    return [result.text for result in results]

# ==============================================================================
# Chainlit Web Interface
# ==============================================================================
@cl.on_chat_start
async def start():
    """Initialize the chat session."""
    # Create dependencies instance with the configured retriever
    deps = RagDeps(retriever=retriever)
    
    # Store the dependencies in the user session
    cl.user_session.set("deps", deps)
    
    # Send welcome message
    await cl.Message(
        content="Hello! I'm your BBC News assistant. I can help you find information from BBC news articles. Ask me anything about current events, politics, technology, sports, or any news topic!"
    ).send()

@cl.on_message
async def main(message: cl.Message):
    """Handle incoming messages."""
    # Get dependencies from user session
    deps = cl.user_session.get("deps")
    
    # Show loading indicator
    msg = cl.Message(content="")
    await msg.send()
    
    try:
        # Run the agent with the user's question
        result = bbc_agent.run_sync(message.content, deps=deps)
        
        # Update the message with the response
        msg.content = result.output
        await msg.update()
        
    except Exception as e:
        # Handle errors gracefully
        msg.content = f"Sorry, I encountered an error: {str(e)}"
        await msg.update()
