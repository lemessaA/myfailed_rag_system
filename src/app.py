import os
from typing import List, Dict, Any
from dotenv import load_dotenv
from pydantic import SecretStr
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from vectordb import VectorDB
from langchain_openai import ChatOpenAI
from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.document_loaders import(
    TextLoader,
    PDFMinerLoader,
    Docx2txtLoader,
    CSVLoader,
)

load_dotenv()

def load_research_puplication(document_path) -> List[str]:
    """ Load research puplications from multiple file types and return as list of strings."""
    
    documents = []
    document_path="data"
    
    # supported loaders for different file types
    loaders_map = {
        ".txt": TextLoader,
        ".pdf": PDFMinerLoader,
        ".docx": Docx2txtLoader,
        ".csv": CSVLoader
    }
    
    if not os.path.exists(document_path):
        print(f" data directory {document_path} not found . please crate it and add files")
        return documents # return an empty list if folder missing 
    
    # loop through all files in the folder
    
    for file in os.listdir(document_path):
        # join the folder path with the filename to get the full path
        file_path = os.path.join(document_path,file)
        
        # split the filename into name and extenstion and convert extenstion to lowercase
        _, ext = os.path.splitext(file.lower())
        
        # check if the files extenstion is one of the support ones
        if ext in loaders_map:
            
            try:
                # get the loader class for this file type
                
                loader_class = loaders_map[ext]
                
                # create an instance of the loader with the file path
                loader = loader_class(file_path)
                
                # load the documents using the loader 
                loaded_docs = loader.load()
                
                # then add all loaded documents to our main documents list
                # loader.load() often returns a list of Document objects, so extend instead of append
                documents.extend(loaded_docs)
                print(f" Successfully loaded: {file}")
            except Exception as e:
                print(f"Error loading {file}: {str(e)}")
        else:
            print(f"Skipped unsupported file:{file}")
    # print the total number of documents loaded
    print(f"\nTotal documents loaded: {len(documents)}")
    
    # Extract the actual text content(page_content) from each document object
    publications = [doc.page_content for doc in documents]
    
    return publications


class RagAssistant:
    """ A simple RAG-based AI assistant using ChromaDB and multiple LLM providers.
        Supports OpenAI, Groq, and Google Gemini APIs.
    """
    
    def __init__(self):
        """ Initialize the RAG assistant."""
        
        # Initialize the LLM
        self.llm = self._initialize_llm()
        if not self.llm:
            raise ValueError(
               " Not valid API key found . please set one of: "
               "OPENAI_API_KEY, GROQ_API_KEY, or GOOGLE_API_KEY in our .env files" 
            )
            # Create a vector database instance (for storing embeddings and retrieval)
        self.vector_db = VectorDB()
        
        # define a prompt template that tells the LLM how to use the context and question
        self.prompt_template = ChatPromptTemplate.from_template(
            """ you are helpul AI research assistant.
            Use the following context t answer the user's question as accurately as possible.
            CONTEXT:
            {context}
            QUESTION:
            {question}
            if the context does not provide enough informaation,
            politely state that answer is not available in the provide data."""
        )
        
        # Build the full retrieval chain:
        # Output parser cleans the output into a readable string 
        self.chain = self.prompt_template | self.llm | StrOutputParser()
        
        # let the user know initialize was successfully
        print("RAG Assistant initialized successfully")
        
    def _initialize_llm(self):
        """ Initialize the LLM  by checking available API keys.
            tries OpenAI -> Groq -> Gemini 
        """
        # Try OpenAI first
        openai_key = os.getenv("OPENAI_API_KEY")
        if openai_key:
            # get model name from environment or use default
            model_name = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
            print(f"Using OpenAI model: {model_name}")
            # Wrap the raw string API key in SecretStr to satisfy the expected type
            openai_api_key = SecretStr(openai_key) if openai_key is not None else None
            return ChatOpenAI(
                api_key=openai_api_key,
                model=model_name,
                temperature=0.0,
            )
        # Try Groq next
        groq_key = os.getenv("GROQ_API_KEY")
        if groq_key:
            model_name = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
            print(f" Using  Groq model:{model_name}")
            # Wrap the raw string API key in SecretStr to satisfy the expected type
            groq_api_key = SecretStr(groq_key) if groq_key is not None else None
            return ChatGroq(
                api_key=groq_api_key,
                model=model_name,
                temperature=0.0,
            )
        # Try Google Gemini
        google_key = os.getenv("GOOGLE_API_KEY")
        if google_key:
            model_name = os.getenv("GOOGLE_MODEL", "gemini-2.0-flash")
            print(f" using google gemini  model: {model_name}")
            # Wrap Google key as SecretStr if needed
            google_api_key = SecretStr(google_key) if google_key is not None else None
            return ChatGoogleGenerativeAI(
                google_api_key=google_api_key,
                model=model_name,
                temperature=0.0,
            )
        # ----No api keys found--
        else:
            raise ValueError(
                " No valid api key found. please set one of : OPENAI_API_KEY, GROQ_API_KEY, or GOOGLE_API_KEY in your .env file ")
    def add_documents(self, documents: List[str]) -> None:
        """ Add documents to the knowledge base.
        Args:
            documents: List of documents
        """
        
        # VectorDB expects List[Dict[str, Any]]; convert simple strings into dicts with a page_content key.
        docs_to_add: List[Dict[str, Any]] = [
            {"page_content": doc} if isinstance(doc, str) else doc for doc in documents
        ]
        self.vector_db.add_documents(docs_to_add)
        print(f"Added {len(docs_to_add)} documents to the knowledge base.")
        print(f"Added {len(documents)} documents to the knowledge base.")
        
            
    def query(self, input_text: str, n_results: int=3) ->str:
        """
        Query the RAG assistant.
        Retrieves the most relevent document chunks and asks the LLM to generate an answer.
        
        Args:
            input_text: The users question.
            n_results: how many related chunks to fetch from the DB.
            
        Returns:
                The AI-generated final answer string.
        """
        # Retrieve top N relevent document chunks from the vector db
        retrieved_docs = self.vector_db.search(input_text, n_results=n_results)
        
        # combine those chunks into a single text context for the LLM
        context = "\n\n".join(retrieved_docs)
        
        # Run the prompt, filling in the context and question -> then pass the LLM chain 
        answer = self.chain.invoke({"context":context, "question": input_text})
        
        return answer
    
    
def main():
    """ main function t0  demonstrate the RAG """
    try:
        # first step: Initialize the RAG assistant(selecting LLM and sets up database)
        print("Initialize RAG Assistant ...")
        assistant = RagAssistant()
        
        #second step: load simple documents from the 'data' folder 
        print(f"\nLoading documents ...")
        sample_docs = load_research_puplication(document_path="data")
        print(f" Loaded {len(sample_docs)} sample documents")
        
        # third step: Add those documents into the vector database for searching 
        assistant.add_documents(sample_docs)
        
        # fourth step: Run an input loop to ask the questions interactively
        print("\nRag Assistant ready by lemi. ask question or type 'quit' to exit.\n")
        done = False # control variables for loop
        
        # loop until the user types "quit"
        
        while not done:
            # Ask the user for a question 
            question = input(" ask me I will help you I'm lemi assistant")
            
            if question.lower() == "quit":
                done = True
            else:
                result = assistant.query(question)
                print("\n ----Answer ---")
                print(result)
                print("-----------------\n")
                
    except Exception as e:
        print(f" Error running RAG assistant:{e}")
        print("make sure you have set up your .env file with at least one API key:")
        print("- OPENAI_API_KEY (OpenAI GPT models)")
        print("- GROQ_API_KEY (Groq Llama models)")
        print("- GOOGLE_API_KEY (Google Gemini models)")
        
        
# only run the main() function if this scripts is executed directly
if __name__ == "__main__":
    main()

        
        

                
                
                
                
                
                
                
                
                
