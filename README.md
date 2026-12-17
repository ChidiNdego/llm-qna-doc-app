# LLM Question-Answering Application

A Streamlit application for question answering over a single uploaded document. The pipeline is retrieval-augmented generation: load the file, split it into chunks, embed the chunks with OpenAI, store them in a Chroma index for the current session, and answer questions with `gpt-3.5-turbo` through a LangChain conversational retrieval chain.

The hosted Heroku demo is retired. Run the app locally with Streamlit or Docker.

Developed by [Chidi Ndego](https://www.linkedin.com/in/chidindego). MIT license.

![Retrieval-augmented generation pipeline: load a document, split it, embed the chunks, store vectors, retrieve, and generate an answer.](./images/rag_pipeline.png)

The figure is a sketch of that pipeline. Class names, models, and defaults below are the ones in `app.py`. The sketch labels the word-processor input DOC; the loader reads `.docx`.

## Architecture

Indexing runs when a file is uploaded and **Add Data** is clicked. Submitting a question reads the index already stored on the Streamlit session. It does not rebuild it.

| Stage | Code | What it does |
| --- | --- | --- |
| Document ingestion | **Add Data**, `load_document` | Writes the upload to `uploaded_files/<stem>/<name>` and loads `.pdf`, `.docx`, or `.txt`. |
| Chunking | `chunk_data` | `RecursiveCharacterTextSplitter`. Sidebar chunk size, default 512. Overlap fixed at 20. |
| Embeddings | `create_embeddings`, `calculate_embedding_cost` | `text-embedding-3-small`, 1536 dimensions. Local cost estimate from tiktoken. |
| Vector store | `Chroma.from_documents` | Chroma index on `st.session_state.vs` for this session. Replaced when **Add Data** runs with a file selected. |
| Retrieval | `vector_store.as_retriever` | Similarity search. Sidebar `k` is the number of chunks, default 3. |
| Generation | `ask_and_get_answer` | `ConversationalRetrievalChain` (`chain_type="stuff"`) with `gpt-3.5-turbo`, temperature 1. |
| Memory | `ConversationBufferMemory` | `memory_key="chat_history"`, `return_messages=True`, kept for the session. |

### Document ingestion

The sidebar uploader accepts `.pdf`, `.docx`, and `.txt` (`type=['pdf', 'docx', 'txt']`). **Add Data** writes the bytes to `uploaded_files/<file stem>/<file name>`, then `load_document` selects a LangChain loader from the extension:

| Extension | Loader |
| --- | --- |
| `.pdf` | `PyPDFLoader` |
| `.docx` | `Docx2txtLoader` |
| `.txt` | `TextLoader` |

`PyPDFLoader` reads the PDF's embedded text. The function returns `None` for any other extension. The OpenAI API key has to be available before **Add Data**, because embedding runs in this step. Supply it in the sidebar or in `.env`, as described under setup.

### Chunking

`chunk_data` splits the loaded documents with `RecursiveCharacterTextSplitter` from `langchain.text_splitter`. The sidebar **Chunk size** control defaults to 512 and allows 100–2048. **Add Data** passes that value in. `chunk_data` also declares a default size of 256, which this UI path leaves unused. Overlap is 20 characters inside `chunk_data`. The sidebar has no overlap control.

After splitting, the sidebar prints the chunk size, the chunk count, and the embedding estimate, then a success message: "File uploaded, chunked and embedded successfully."

### Embeddings

`create_embeddings` calls `OpenAIEmbeddings` (`langchain_openai`) with model `text-embedding-3-small` and `dimensions=1536`.

`calculate_embedding_cost` counts tokens with `tiktoken.encoding_for_model('text-embedding-3-small')` over each chunk's `page_content`. The displayed estimate is:

```text
token_count / 1000 * 0.0004
```

That rate is hardcoded. The figure covers embedding tokens for the chunks. Chat-completion tokens from later questions are outside it.

### Chroma vector store

`Chroma.from_documents` (`langchain_community.vectorstores.Chroma`) builds the index from the chunks and embeddings and stores it on `st.session_state.vs`. The call passes no persist directory. The app reads the index only from that session value, so a new Streamlit session starts without it. The next **Add Data** with a file selected replaces it. One document is active at a time.

### Retrieval and generation

`ask_and_get_answer` builds a new chain on every question:

- The retriever is Chroma similarity search (`search_type="similarity"`, `search_kwargs={"k": k}`). Sidebar **k** defaults to 3 and allows 1–20. `k` is how many chunks are retrieved.
- The chain is `ConversationalRetrievalChain.from_llm` (`langchain.chains`) with `chain_type="stuff"`, so those chunk texts are placed in one prompt.
- The chat model is `ChatOpenAI` (`langchain_openai`), model `gpt-3.5-turbo`, `temperature=1`.
- Memory is a `ConversationBufferMemory` (`langchain.memory`) created once per session.

The UI keeps `chain.invoke(q)["answer"]` and renders it with `streamlit_chat`. User and assistant turns alternate in `st.session_state.messages`. The transcript shows that answer string. Source passages and page numbers are left out of it.

`clear_history` runs when chunk size or `k` changes, and when **Add Data** is clicked. Once `history` exists, which is after the first successful answer, the callback deletes `history` and `messages`. It leaves `ConversationBufferMemory` and `st.session_state.vs` in place, so a later answer can still use turns that have left the transcript. The index changes when **Add Data** runs again with a file selected.

Embedding sends chunk text to OpenAI. Answering sends the question to `ConversationalRetrievalChain`, which calls the retriever and `gpt-3.5-turbo` with the session memory attached. The key is stored on the process as `OPENAI_API_KEY`.

## Setup

### Prerequisites

- Python 3.11. The Docker image uses `python:3.11-slim`. Use 3.11 locally so the environment matches the image.
- An [OpenAI API key](https://platform.openai.com/api-keys) that can call `text-embedding-3-small` and `gpt-3.5-turbo`.
- Packages from `requirements.txt`: `openai`, `langchain`, `langchain-openai`, `pypdf`, `docx2txt`, `chromadb`, `tiktoken`, `streamlit`, `streamlit-chat`, `python-dotenv`, and `pysqlite3`.

Versions in `requirements.txt` are unpinned, so two installs at different times can resolve different releases. The repository has no lockfile.

### Streamlit

```bash
git clone https://github.com/ChidiNdego/llm-qna-doc-app.git
cd llm-qna-doc-app
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

If the 3.11 interpreter is installed as `python3`, use that name in place of `python3.11`. Check with `python3 --version`.

Set the key in a `.env` file in the project directory, or paste it into the sidebar after startup:

```bash
OPENAI_API_KEY=sk-...
```

On startup, `load_dotenv(find_dotenv(), override=True)` loads that file when `find_dotenv()` finds one, and those values override variables already set in the environment. A non-empty sidebar value then replaces `OPENAI_API_KEY` for the process. Leave the key out of git. `.dockerignore` excludes `.env`. This repository has no `.gitignore`.

```bash
streamlit run app.py
```

Streamlit serves http://localhost:8501 by default.

Chroma uses SQLite. A local process uses the interpreter's `sqlite3` module. `app.py` does not import `pysqlite3`. The Docker image is what redirects Chroma onto `pysqlite3`, as described next.

### Docker

`Dockerfile` builds on `python:3.11-slim`. It installs compilers, compiles SQLite 3.45.2 from the `sqlite-autoconf-3450200` sources with `--enable-fts5`, installs `requirements.txt`, and adds an empty `google.colab` package so Chroma imports `pysqlite3`. The container command is:

```text
streamlit run app.py --server.port $PORT
```

The image runs the process as `appuser` (uid 10001) with home `/nonexistent` and `--no-create-home`. It does not change ownership of `/app`.

`compose.yaml` builds this image and publishes host port 8000 to container port 8000. It does not set `PORT`. The commented Postgres service in that file is unused template text.

Build and run the image with `PORT` set to the published port:

```bash
docker build -t llm-qna-doc-app .
docker run --rm -e PORT=8000 -p 8000:8000 llm-qna-doc-app
```

Then open http://localhost:8000.

`PORT=8000 docker compose up --build` does not put `PORT` inside the container, because `compose.yaml` never passes that variable through. `README.Docker.md` shows the stock `docker compose up --build` command and does not mention `PORT`.

**Add Data** creates `uploaded_files/` in the working directory, which is `/app` in the container. `appuser` cannot create that directory. Streamlit also keeps local config under the home directory, and this image does not create `/nonexistent`. Use the Streamlit steps above to index a document and ask questions.

## Using the app

1. Enter an OpenAI API key in the sidebar, unless `OPENAI_API_KEY` is already set.
2. Upload a `.pdf`, `.docx`, or `.txt` file.
3. Optionally change **Chunk size** and **k**.
4. Click **Add Data** and wait for the chunk count and embedding estimate.
5. Type a question in "Ask a question about the content of your file:" and click **Submit**. Further questions go out with the session's `ConversationBufferMemory`.

**Submit** before **Add Data** has no effect. The handler runs only when `st.session_state.vs` exists, and it shows no error in that case.

![Local Streamlit session after Add Data, with the chunk count and estimated embedding cost in the sidebar.](./images/local_deployment.jpeg)

![Question and answer in the Streamlit UI. The address bar shows the retired Heroku host; that deployment is no longer served.](./images/web_app.jpeg)

![A follow-up question answered in the same session. The address bar shows the retired Heroku host.](./images/conversational_memory.jpeg)

## Limitations

- The Chroma index and the conversation live on the Streamlit session. A new session starts without them. The app never passes a Chroma persist directory.
- **Add Data** with a file selected replaces `st.session_state.vs`. A single document is indexed at a time.
- Chunk overlap is fixed at 20 characters.
- `chain_type="stuff"` places all `k` chunks in one prompt. A large chunk size together with a large `k` can overflow the model context window. `temperature=1` samples a new completion on each submit, so the same question can come back with different wording. The transcript contains the answer text only.
- After an answer exists, changing chunk size or `k`, or clicking **Add Data**, clears the bubbles and leaves `ConversationBufferMemory` in place. The index is unchanged until **Add Data** runs with a file selected.
- The embedding dollar amount uses the fixed rate `$0.0004` per 1,000 tokens. It is an in-app estimate of embedding tokens.
- Uploaded files remain under `uploaded_files/` until they are removed outside the app.
- `requirements.txt` does not pin versions, and the repository includes no tests or evaluation set.
- The Docker image binds `$PORT`, which Compose does not set, and `appuser` cannot write `/app` or a home directory. Index a file with the local Streamlit setup.
- PDF text comes from `PyPDFLoader`. The app has no OCR step.

## Repository layout

| Path | Role |
| --- | --- |
| `app.py` | Streamlit UI and the RAG pipeline. |
| `requirements.txt` | Unpinned Python dependencies. |
| `Dockerfile` | Python 3.11 image, SQLite 3.45.2 build, Chroma `pysqlite3` workaround, Streamlit on `$PORT`. |
| `compose.yaml` | Single `server` service, port 8000. |
| `README.Docker.md` | Stock Docker Compose notes. |
| `images/` | Pipeline sketch and UI screenshots. |
| `LICENSE` | MIT license. |

## License and contact

Released under the MIT license. Copyright (c) 2024 Chidi Ndego. See [LICENSE](./LICENSE).

- [LinkedIn](https://www.linkedin.com/in/chidindego)
- [Email](mailto:chidindego@gmail.com)
- [Twitter](https://twitter.com/SoyChidi)
