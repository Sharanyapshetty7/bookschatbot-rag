
import streamlit as st
import os
import tempfile
import hashlib

from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

load_dotenv()

st.set_page_config(
    page_title="Book AI Assistant",
    page_icon="📚",
    layout="wide"
)

DB_PATH = "chroma_db"

# --------------------------------------------------
# LOAD MODELS
# --------------------------------------------------

@st.cache_resource
def load_embedding_model():

    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


@st.cache_resource
def load_llm():

    return ChatGoogleGenerativeAI(
        model="gemini-3.6-flash",
        temperature=0.3
    )


embedding_model = load_embedding_model()
llm = load_llm()

# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "retriever" not in st.session_state:
    st.session_state.retriever = None

if "book_name" not in st.session_state:
    st.session_state.book_name = None

if "messages" not in st.session_state:
    st.session_state.messages = []

# --------------------------------------------------
# SIDEBAR - BOOK UPLOAD
# --------------------------------------------------

st.sidebar.title("📚 Book Assistant")

st.sidebar.write("Upload a PDF book to start chatting.")

uploaded_file = st.sidebar.file_uploader(
    "Upload your book",
    type=["pdf"]
)

if uploaded_file is not None:

    st.sidebar.success(
        f"Selected: {uploaded_file.name}"
    )

    if st.sidebar.button(
        "Process Book",
        use_container_width=True
    ):

        temp_path = None

        try:

            with st.spinner(
                "Processing your book... Please wait."
            ):

                # Save uploaded PDF temporarily

                file_bytes = uploaded_file.getvalue()

                file_hash = hashlib.sha256(
                    file_bytes
                ).hexdigest()

                collection_name = "book_" + file_hash[:20]

                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=".pdf"
                ) as temp_file:

                    temp_file.write(file_bytes)
                    temp_path = temp_file.name

                # Load PDF

                loader = PyPDFLoader(temp_path)

                documents = loader.load()

                # Split into chunks

                splitter = RecursiveCharacterTextSplitter(
                    chunk_size=1000,
                    chunk_overlap=200
                )

                chunks = splitter.split_documents(
                    documents
                )

                if not chunks:
                    raise ValueError(
                        "No readable text found in this PDF."
                    )

                # Create / access Chroma collection

                vectorstore = Chroma(
                    collection_name=collection_name,
                    embedding_function=embedding_model,
                    persist_directory=DB_PATH
                )

                # Stable IDs prevent duplicate chunks
                # when the same book is uploaded again.

                ids = [
                    f"{file_hash}_{i}"
                    for i in range(len(chunks))
                ]

                vectorstore.add_documents(
                    documents=chunks,
                    ids=ids
                )

                # Create retriever

                retriever = vectorstore.as_retriever(
                    search_type="mmr",
                    search_kwargs={
                        "k": 4,
                        "fetch_k": 10,
                        "lambda_mult": 0.5
                    }
                )

                # Save in session

                st.session_state.retriever = retriever

                st.session_state.book_name = uploaded_file.name

                st.session_state.messages = []

            st.sidebar.success("Book processed successfully!")

        except Exception as e:

            st.sidebar.error(
                f"Error processing book: {e}"
            )

        finally:

            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)

# --------------------------------------------------
# MAIN PAGE
# --------------------------------------------------

st.title("📚 AI Book Assistant")

st.caption(
    "Upload a book and have an intelligent conversation with it."
)

if st.session_state.book_name:

    st.info(
        f"Currently reading: {st.session_state.book_name}"
    )

else:

    st.warning(
        "Please upload and process a PDF book using the sidebar."
    )

# --------------------------------------------------
# PROMPT TEMPLATE
# --------------------------------------------------

prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
            You are an intelligent book assistant.

            Answer questions using ONLY the provided context.

            Do not use external knowledge.

            If the answer is not available in the context,
            say:
            "I could not find the answer in the uploaded book."

            Give clear, structured and easy-to-understand answers.

            When possible, mention the page numbers supporting
            your answer.
            """
        ),
        (
            "human",
            """
            Context:

            {context}

            Question:

            {question}
            """
        )
    ]
)

# --------------------------------------------------
# DISPLAY CHAT HISTORY
# --------------------------------------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

# --------------------------------------------------
# CHAT INPUT
# --------------------------------------------------

query = st.chat_input(
    "Ask something about your book..."
)

if query:

    if st.session_state.retriever is None:

        st.warning(
            "Please upload and process a book first."
        )

    else:

        # Display user question

        st.session_state.messages.append(
            {
                "role": "user",
                "content": query
            }
        )

        with st.chat_message("user"):
            st.markdown(query)

        # Retrieve relevant chunks

        with st.chat_message("assistant"):

            with st.spinner("Searching your book..."):

                try:

                    docs = st.session_state.retriever.invoke(
                        query
                    )

                    # Prepare context with page numbers

                    context = "\n\n".join(
                        [
                            f"[Page {doc.metadata.get('page', 0) + 1}]\n"
                            f"{doc.page_content}"
                            for doc in docs
                        ]
                    )

                    # Generate prompt

                    final_prompt = prompt.invoke(
                        {
                            "context": context,
                            "question": query
                        }
                    )

                    # Gemini response

                    response = llm.invoke(final_prompt)

                    answer = response.content

                    # Handle text-block responses

                    if isinstance(answer, list):

                        answer = "\n".join(
                            block["text"]
                            for block in answer
                            if isinstance(block, dict)
                            and block.get("type") == "text"
                        )

                    st.markdown(answer)

                    # Show source pages

                    with st.expander("📖 View source pages"):

                        for doc in docs:

                            page = doc.metadata.get(
                                "page", 0
                            ) + 1

                            st.write(f"Page {page}")

                            st.write(
                                doc.page_content[:500]
                            )

                    # Save assistant response

                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": answer
                        }
                    )

                except Exception as e:

                    st.error(
                        f"Something went wrong: {e}"
                    )
