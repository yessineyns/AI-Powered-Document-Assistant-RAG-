// Document Assistant frontend.
// Plain JavaScript: it calls the FastAPI REST endpoints with fetch() and
// updates the page. The API key is never here; only the backend has it.

// The page is served by FastAPI itself, so the API is on the same address
// and relative paths like "/ask" just work.

const fileInput = document.getElementById("file-input");
const fileLabel = document.getElementById("file-label");
const uploadForm = document.getElementById("upload-form");
const uploadButton = document.getElementById("upload-button");
const uploadStatus = document.getElementById("upload-status");
const documentList = document.getElementById("document-list");
const documentsEmpty = document.getElementById("documents-empty");
const messages = document.getElementById("messages");
const chatEmpty = document.getElementById("chat-empty");
const questionForm = document.getElementById("question-form");
const questionInput = document.getElementById("question-input");
const askButton = document.getElementById("ask-button");
const clearButton = document.getElementById("clear-button");

const MAX_UPLOAD_MB = 20; // the server checks this too; this check just saves a slow upload

// ---------------------------------------------------------------------------
// API helper
// ---------------------------------------------------------------------------

// Send a request and return the parsed JSON.
// If the server answers with an error, throw an Error with its readable
// message (FastAPI puts it in the "detail" field).
async function apiRequest(path, options = {}) {
  let response;
  try {
    response = await fetch(path, options);
  } catch (networkError) {
    throw new Error("Cannot reach the server. Is the backend running?");
  }

  const data = await response.json().catch(() => null);
  if (!response.ok) {
    let message = `Request failed (HTTP ${response.status}).`;
    if (data && typeof data.detail === "string") {
      message = data.detail;
    } else if (response.status === 422) {
      message = "The request was not valid. Please check your input.";
    }
    throw new Error(message);
  }
  return data;
}

// ---------------------------------------------------------------------------
// Documents
// ---------------------------------------------------------------------------

function setUploadStatus(text, isError = false) {
  uploadStatus.textContent = text;
  uploadStatus.classList.toggle("error", isError);
}

async function uploadDocument(file) {
  if (file.size > MAX_UPLOAD_MB * 1024 * 1024) {
    setUploadStatus(`The file is too large. The maximum size is ${MAX_UPLOAD_MB} MB.`, true);
    return;
  }

  // FormData builds a multipart/form-data body, the format used for file uploads.
  const formData = new FormData();
  formData.append("file", file);

  uploadButton.disabled = true;
  setUploadStatus(`Processing ${file.name}…`);
  try {
    const result = await apiRequest("/documents", { method: "POST", body: formData });
    setUploadStatus(`Added ${result.filename}: ${result.pages} pages, ${result.chunks} chunks.`);
    uploadForm.reset();
    fileLabel.textContent = "Choose a PDF file";
    await loadDocuments();
  } catch (error) {
    setUploadStatus(error.message, true);
    uploadButton.disabled = false;
  }
}

async function loadDocuments() {
  try {
    const documents = await apiRequest("/documents");
    renderDocuments(documents);
  } catch (error) {
    setUploadStatus(error.message, true);
  }
}

function renderDocuments(documents) {
  documentList.innerHTML = "";
  documentsEmpty.hidden = documents.length > 0;

  for (const doc of documents) {
    const item = document.createElement("li");

    const name = document.createElement("span");
    name.className = "document-name";
    name.textContent = doc.filename;
    const meta = document.createElement("span");
    meta.className = "document-meta";
    meta.textContent = `${doc.pages} pages · ${doc.chunks} chunks`;
    name.appendChild(meta);

    const deleteButton = document.createElement("button");
    deleteButton.type = "button";
    deleteButton.className = "delete-button";
    deleteButton.textContent = "Delete";
    deleteButton.setAttribute("aria-label", `Delete ${doc.filename}`);
    deleteButton.addEventListener("click", () => deleteDocument(doc.document_id, doc.filename));

    item.append(name, deleteButton);
    documentList.appendChild(item);
  }
}

async function deleteDocument(documentId, filename) {
  if (!confirm(`Delete "${filename}" and all its stored passages?`)) {
    return;
  }
  try {
    await apiRequest(`/documents/${encodeURIComponent(documentId)}`, { method: "DELETE" });
    setUploadStatus(`Deleted ${filename}.`);
    await loadDocuments();
  } catch (error) {
    setUploadStatus(error.message, true);
  }
}

// ---------------------------------------------------------------------------
// Chat
// ---------------------------------------------------------------------------

// Add the answer text to an element, turning citations like
// "[notes.pdf, p. 4]" into highlighted marks.
// Only textContent and createElement are used, never innerHTML, so text that
// comes from documents or the AI can never inject HTML or scripts.
function appendTextWithCitations(element, text) {
  const citationPattern = /\[[^\[\]]+?, p\. \d+\]/g;
  let lastIndex = 0;
  for (const match of text.matchAll(citationPattern)) {
    element.append(text.slice(lastIndex, match.index));
    const mark = document.createElement("span");
    mark.className = "citation";
    mark.textContent = match[0];
    element.append(mark);
    lastIndex = match.index + match[0].length;
  }
  element.append(text.slice(lastIndex));
}

function renderSources(sources) {
  const details = document.createElement("details");
  details.className = "sources";
  const summary = document.createElement("summary");
  summary.textContent = `Sources (${sources.length} passages)`;
  details.appendChild(summary);

  for (const source of sources) {
    const box = document.createElement("div");
    box.className = "source";

    const title = document.createElement("div");
    title.className = "source-title";
    title.textContent = `${source.filename}, page ${source.page} `;
    const score = document.createElement("span");
    score.className = "source-score";
    score.textContent = `(similarity ${Math.round(source.score * 100)}%)`;
    title.appendChild(score);

    const passage = document.createElement("p");
    passage.className = "source-text";
    passage.textContent = source.text;

    box.append(title, passage);
    details.appendChild(box);
  }
  return details;
}

// Add one message to the chat and return its element.
// role is "user", "assistant", "pending" or "error".
function renderMessage(role, text, sources = []) {
  chatEmpty.hidden = true;

  const message = document.createElement("div");
  message.className = role === "user" ? "message message-user" : `message message-assistant message-${role}`;

  const paragraph = document.createElement("p");
  paragraph.className = "message-text";
  if (role === "assistant") {
    appendTextWithCitations(paragraph, text);
  } else {
    paragraph.textContent = text;
  }
  message.appendChild(paragraph);

  if (sources.length > 0) {
    message.appendChild(renderSources(sources));
  }

  messages.appendChild(message);
  messages.scrollTop = messages.scrollHeight;
  return message;
}

async function askQuestion(question) {
  renderMessage("user", question);
  const pending = renderMessage("pending", "Searching your documents…");
  askButton.disabled = true;

  try {
    const result = await apiRequest("/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    });
    pending.remove();
    renderMessage("assistant", result.answer, result.sources);
  } catch (error) {
    pending.remove();
    renderMessage("error", error.message);
  } finally {
    askButton.disabled = false;
    questionInput.focus();
  }
}

function clearChat() {
  messages.querySelectorAll(".message").forEach((message) => message.remove());
  chatEmpty.hidden = false;
}

// ---------------------------------------------------------------------------
// Event listeners
// ---------------------------------------------------------------------------

fileInput.addEventListener("change", () => {
  const file = fileInput.files[0];
  fileLabel.textContent = file ? file.name : "Choose a PDF file";
  uploadButton.disabled = !file;
  setUploadStatus("");
});

uploadForm.addEventListener("submit", (event) => {
  event.preventDefault(); // stop the browser from reloading the page
  const file = fileInput.files[0];
  if (file) {
    uploadDocument(file);
  }
});

questionForm.addEventListener("submit", (event) => {
  event.preventDefault();
  const question = questionInput.value.trim();
  if (!question) {
    return;
  }
  questionInput.value = "";
  askQuestion(question);
});

// Enter sends the question, Shift+Enter adds a new line.
questionInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    questionForm.requestSubmit();
  }
});

clearButton.addEventListener("click", clearChat);

// Show the stored documents as soon as the page opens.
loadDocuments();
