
# 📚 AI Book Assistant – Chat with Your PDF

An AI-powered RAG (Retrieval-Augmented Generation) application that allows users to upload PDF books and ask questions about their content using a conversational interface.

The application uses LangChain, Google Gemini, Hugging Face Embeddings, ChromaDB and Streamlit to provide context-based answers from uploaded books.

## 🚀 Features

- Upload PDF books.
- Extract text from PDF documents.
- Split documents into smaller chunks.
- Generate embeddings using Hugging Face.
- Store embeddings in ChromaDB.
- Retrieve relevant information using MMR search.
- Ask questions about uploaded books.
- Generate context-based answers using Gemini.
- Display retrieved source pages.
- Maintain chat history during the session.

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Streamlit | User interface |
| LangChain | RAG application framework |
| Google Gemini | Large Language Model |
| Hugging Face | Text embeddings |
| ChromaDB | Vector database |
| PyPDFLoader | PDF document loading |
| RecursiveCharacterTextSplitter | Text chunking |

## 📂 Project Structure

```text
gen-ai/
│
├── app.py
├── main.py
├── create_database.py
├── requirements.txt
├── README.md
├── .env
│
├── chroma_db/
│
└── document_loaders/
```

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the Project Folder

```bash
cd gen-ai
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate Virtual Environment

For Windows:

```powershell
.venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Configure API Key

Create a `.env` file in the project directory.

Add your Gemini API key:

```env
GOOGLE_API_KEY=your_gemini_api_key
```

**Note:** Never share your API key publicly.

## ▶️ Run the Application

Execute the following command:

```bash
streamlit run app.py
```

The application will open in your browser.

## 🔍 How It Works

### 1. Document Ingestion

- User uploads a PDF book.
- PyPDFLoader extracts the text.
- RecursiveCharacterTextSplitter divides the text into chunks.
- Hugging Face generates embeddings.
- ChromaDB stores the chunks and embeddings.

### 2. Retrieval

- User enters a question.
- Retriever searches the vector database.
- MMR retrieves relevant document chunks.
- Retrieved context is passed to Gemini.

### 3. Answer Generation

- Gemini processes the retrieved context.
- Generates an answer based on the uploaded book.
- Streamlit displays the response to the user.

## 🧠 Models Used

**LLM:**
- Google Gemini (`gemini-3.6-flash`)

**Embedding Model:**
- `sentence-transformers/all-MiniLM-L6-v2`

## 🗄️ Vector Database

ChromaDB is used to store document embeddings.

Each uploaded PDF gets its own collection, allowing different books to be stored separately within the same database directory.

The existing vector database is preserved when new books are uploaded.

## 🔮 Future Improvements

- Support multiple PDF uploads.
- Add conversation memory.
- Add user authentication.
- Support scanned PDFs using OCR.
- Add book management and deletion.
- Improve source citations.
- Deploy the application online.

## 👨‍💻 Author

**Sharanya Praveen Shetty**

AI / ML Enthusiast | Exploring Generative AI, RAG and LangChain.

---

⭐ If you find this project useful, consider giving it a star!
