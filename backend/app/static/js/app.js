const filesInput = document.getElementById("filesInput");
const uploadBtn = document.getElementById("uploadBtn");
const uploadStatus = document.getElementById("uploadStatus");
const documentsList = document.getElementById("documentsList");
const refreshBtn = document.getElementById("refreshBtn");
const askBtn = document.getElementById("askBtn");
const questionInput = document.getElementById("question");
const allDocumentsCheckbox = document.getElementById("allDocuments");
const resultElement = document.getElementById("result");
const sourceInfo = document.getElementById("sourceInfo");
const sourcePassage = document.getElementById("sourcePassage");
const dropZone = document.getElementById("dropZone");
const documentCount = document.getElementById("documentCount");

let documents = [];
let droppedFiles = [];

function escapeHTML(value) {
    return String(value ?? "").replace(/[&<>"']/g, (char) => ({
        "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
    })[char]);
}

function formatBytes(bytes) {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function selectedDocumentIds() {
    if (allDocumentsCheckbox.checked) return null;
    return [...document.querySelectorAll(".document-checkbox:checked")].map(el => el.value);
}

async function loadDocuments() {
    documentsList.innerHTML = '<p class="muted">Đang tải danh sách...</p>';
    try {
        const response = await fetch("/api/documents");
        if (!response.ok) throw new Error("Không tải được danh sách tài liệu.");
        const data = await response.json();
        documents = data.documents || [];
        renderDocuments();
    } catch (error) {
        documentsList.innerHTML = `<p class="muted">${escapeHTML(error.message)}</p>`;
    }
}

function renderDocuments() {
    if (documentCount) documentCount.textContent = String(documents.length);
    if (documents.length === 0) {
        documentsList.innerHTML = '<p class="muted">Chưa có tài liệu. Hãy upload PDF, DOCX hoặc TXT.</p>';
        return;
    }

    documentsList.innerHTML = documents.map(doc => {
        const extension = escapeHTML(doc.extension.replace(".", "").toUpperCase());
        const pageText = doc.page_count ? ` · ${doc.page_count} trang` : "";
        return `
            <div class="document-item">
                <input class="document-checkbox" type="checkbox" value="${escapeHTML(doc.document_id)}" checked aria-label="Chọn tài liệu">
                <span class="file-icon">${extension}</span>
                <div class="document-main">
                    <div class="document-name" title="${escapeHTML(doc.filename)}">${escapeHTML(doc.filename)}</div>
                    <div class="document-meta">${formatBytes(doc.size_bytes)} · ${doc.chunk_count} đoạn${pageText}</div>
                </div>
                <button class="delete-button" data-delete-id="${escapeHTML(doc.document_id)}">Xóa</button>
            </div>`;
    }).join("");

    documentsList.querySelectorAll(".document-checkbox").forEach(input => {
        input.disabled = allDocumentsCheckbox.checked;
        input.checked = !allDocumentsCheckbox.checked;
    });
    documentsList.querySelectorAll("[data-delete-id]").forEach(button => {
        button.addEventListener("click", () => deleteDocument(button.dataset.deleteId));
    });
}

function updateUploadSelection() {
    const files = [...filesInput.files];
    if (!files.length) {
        uploadStatus.textContent = "Chưa có file nào được chọn";
        uploadStatus.className = "status-message";
        return;
    }
    uploadStatus.textContent = `${files.length} file đã chọn · ${formatBytes(files.reduce((sum, file) => sum + file.size, 0))}`;
    uploadStatus.className = "status-message success";
}

async function uploadFiles(droppedFiles = null) {
    const files = droppedFiles ? [...droppedFiles] : [...filesInput.files];
    if (!files.length) {
        uploadStatus.textContent = "Bạn chưa chọn file.";
        uploadStatus.className = "status-message error";
        return;
    }

    uploadBtn.disabled = true;
    uploadStatus.className = "status-message";
    const outcomes = [];

    try {
        for (const file of files) {
            const formData = new FormData();
            formData.append("file", file);
            uploadStatus.textContent = `Đang upload và lập chỉ mục: ${file.name}`;

            const response = await fetch("/api/documents/upload", {
                method: "POST",
                body: formData
            });
            const data = await response.json();
            if (!response.ok) throw new Error(`${file.name}: ${data.detail || "Upload thất bại"}`);
            outcomes.push(`${file.name}: thành công (${data.document.chunk_count} đoạn)`);
        }
        uploadStatus.textContent = outcomes.join(" | ");
        filesInput.value = "";
        await loadDocuments();
    } catch (error) {
        uploadStatus.textContent = error.message;
        uploadStatus.className = "status-message error";
        await loadDocuments();
    } finally {
        uploadBtn.disabled = false;
    }
}

async function deleteDocument(documentId) {
    if (!confirm("Bạn có chắc muốn xóa tài liệu này?")) return;
    try {
        const response = await fetch(`/api/documents/${encodeURIComponent(documentId)}`, { method: "DELETE" });
        const data = await response.json();
        if (!response.ok) throw new Error(data.detail || "Không thể xóa tài liệu.");
        await loadDocuments();
    } catch (error) {
        alert(error.message);
    }
}

function renderSource(source) {
    if (!source) {
        sourceInfo.textContent = "";
        sourcePassage.textContent = "Không có đoạn nguồn để hiển thị.";
        return;
    }

    const page = source.page_number ? ` · Trang ${source.page_number}` : ` · Đoạn ${source.chunk_index + 1}`;
    sourceInfo.textContent = `Nguồn: ${source.filename}${page} · Retrieval score: ${source.retrieval_score}`;
    const passage = source.passage || "";
    const hasSpan = Number.isInteger(source.start_char)
        && Number.isInteger(source.end_char)
        && source.start_char >= 0
        && source.end_char > source.start_char
        && source.end_char <= passage.length;

    if (!hasSpan) {
        sourcePassage.textContent = passage;
        return;
    }
    sourcePassage.innerHTML = `${escapeHTML(passage.slice(0, source.start_char))}<mark>${escapeHTML(passage.slice(source.start_char, source.end_char))}</mark>${escapeHTML(passage.slice(source.end_char))}`;
}

function renderAnswer(data) {
    const found = data.is_answerable;
    const answer = found ? escapeHTML(data.answer) : "Không tìm thấy câu trả lời phù hợp trong các đoạn tài liệu đã truy xuất.";
    resultElement.innerHTML = `
        <div>
            <div class="answer-label">${found ? "✓ ANSWER FOUND" : "— NO ANSWER"}</div>
            <div class="answer-box ${found ? "" : "no-answer"}"><p class="answer-text">${answer}</p></div>
            <div class="result-meta">
                <span>Thời gian: ${Number(data.processing_time_ms).toFixed(2)} ms</span>
                <span>Thiết bị: ${escapeHTML(data.device)}</span>
                <span>Model: ${escapeHTML(data.model_name)}</span>
            </div>
        </div>`;
    renderSource(data.source);
}

async function askQuestion() {
    const question = questionInput.value.trim();
    if (!question) {
        resultElement.innerHTML = '<div class="error-message">Vui lòng nhập câu hỏi.</div>';
        return;
    }
    if (!documents.length) {
        resultElement.innerHTML = '<div class="error-message">Bạn cần upload ít nhất một tài liệu trước.</div>';
        return;
    }

    const documentIds = selectedDocumentIds();
    if (documentIds !== null && documentIds.length === 0) {
        resultElement.innerHTML = '<div class="error-message">Hãy chọn ít nhất một tài liệu hoặc bật “Tìm trong tất cả tài liệu”.</div>';
        return;
    }

    askBtn.disabled = true;
    askBtn.innerHTML = "<span>Đang truy xuất và phân tích...</span><span>◌</span>";
    resultElement.innerHTML = '<div class="empty-state"><div class="empty-symbol">...</div><h3>Đang tìm câu trả lời</h3><p>BM25 đang tìm các đoạn liên quan, sau đó XLM-RoBERTa sẽ phân tích các đoạn phù hợp.</p></div>';
    sourceInfo.textContent = "";
    sourcePassage.textContent = "Đang truy xuất văn bản nguồn...";

    try {
        const response = await fetch("/api/qa/ask", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ question, document_ids: documentIds })
        });
        const data = await response.json();
        if (!response.ok) throw new Error(data.detail || `HTTP ${response.status}`);
        renderAnswer(data);
    } catch (error) {
        resultElement.innerHTML = `<div class="error-message">${escapeHTML(error.message)}</div>`;
        sourceInfo.textContent = "";
        sourcePassage.textContent = "";
    } finally {
        askBtn.disabled = false;
        askBtn.innerHTML = "<span>Đặt câu hỏi</span><span>→</span>";
    }
}

allDocumentsCheckbox?.addEventListener("change", () => {
    document.querySelectorAll(".document-checkbox").forEach(input => {
        input.disabled = allDocumentsCheckbox.checked;
        input.checked = !allDocumentsCheckbox.checked;
    });
});
uploadBtn?.addEventListener("click", () => uploadFiles());
refreshBtn?.addEventListener("click", loadDocuments);
askBtn?.addEventListener("click", askQuestion);
questionInput?.addEventListener("keydown", event => {
    if (event.key === "Enter" && !event.shiftKey) {
        event.preventDefault();
        askQuestion();
    }
});
filesInput?.addEventListener("change", () => {
    const files = [...filesInput.files];
    uploadStatus.textContent = files.length
        ? `Đã chọn: ${files.map(file => file.name).join(", ")}`
        : "Chưa có file nào được chọn";
    uploadStatus.className = "status-message";
});

dropZone?.addEventListener("dragover", event => {
    event.preventDefault();
    dropZone.classList.add("dragover");
});
dropZone?.addEventListener("dragleave", () => {
    dropZone.classList.remove("dragover");
});
dropZone?.addEventListener("drop", event => {
    event.preventDefault();
    dropZone.classList.remove("dragover");
    const files = [...(event.dataTransfer?.files || [])];
    if (files.length) uploadFiles(files);
});

loadDocuments();
