"""Interactive terminal CLI for the Union Budget 2026-27 RAG system."""

import logging
import uuid

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from app.config.settings import Settings
from app.evaluation.evaluator import evaluate_retrieval
from app.ingestion.pipeline import run_ingestion_pipeline
from app.services.qa_service import BudgetQAService

logger = logging.getLogger(__name__)


class BudgetCLI:
    """Interactive terminal interface with plain text labels and no emoji icons."""

    EXIT_COMMANDS = {"exit", "quit", "q"}

    def __init__(
        self,
        settings: Settings,
        console: Console | None = None,
        qa_service: BudgetQAService | None = None,
    ) -> None:
        self.settings = settings
        self.console = console or Console()
        self._qa_service = qa_service
        self.thread_id = f"cli-{uuid.uuid4().hex[:8]}"

    @property
    def qa_service(self) -> BudgetQAService:
        """Lazily initialize the heavy embedding/ChromaDB service only when needed."""
        if self._qa_service is None:
            self._qa_service = BudgetQAService(settings=self.settings)
        return self._qa_service

    def render_banner(self) -> None:
        """Display the startup header and active configuration summary."""
        summary = (
            f"[bold]{self.settings.app_name}[/bold]\n"
            f"Environment : {self.settings.app_env}\n"
            f"LLM Config  : {self.settings.llm_provider} ({self.settings.llm_model})\n"
            f"Embeddings  : {self.settings.embedding_model} ({self.settings.embedding_device})\n"
            f"Session ID  : {self.thread_id}\n"
            "Commands    : help | status | ingest | index | search <q> | eval | new | clear | exit"
        )
        self.console.print(Panel(summary, title="System Ready", border_style="blue"))

    def render_help(self) -> None:
        """Display supported CLI commands in a structured table."""
        table = Table(title="Available Commands", show_header=True, header_style="bold")
        table.add_column("Command", style="cyan", no_wrap=True)
        table.add_column("Description")
        table.add_row("help", "Show available commands")
        table.add_row("status", "Show active configuration and local storage paths")
        table.add_row("ingest", "Download, validate, and extract official budget PDFs")
        table.add_row("index", "Chunk processed documents and index embeddings into ChromaDB")
        table.add_row("search <query>", "Retrieve relevant chunks and citations without LLM")
        table.add_row("eval", "Run retrieval benchmark evaluation (Hit@5 and MRR)")
        table.add_row("new", "Start a new conversation thread")
        table.add_row("clear", "Clear the terminal display")
        table.add_row("exit / quit", "Exit the application")
        table.add_row("<question>", "Ask a question about Union Budget 2026-27")
        self.console.print(table)

    def render_status(self) -> None:
        """Display configured paths and readiness indicators."""
        raw_pdfs = list(self.settings.raw_data_dir.glob("*.pdf"))
        processed_docs = list(self.settings.processed_data_dir.glob("*.json"))
        table = Table(title="System Status", show_header=True, header_style="bold")
        table.add_column("Component", style="cyan", no_wrap=True)
        table.add_column("Value")
        table.add_row("Raw PDFs Directory", str(self.settings.raw_data_dir))
        table.add_row("Downloaded Raw PDFs", str(len(raw_pdfs)))
        table.add_row("Processed Data Dir", str(self.settings.processed_data_dir))
        table.add_row("Processed Documents", str(len(processed_docs)))
        table.add_row("ChromaDB Directory", str(self.settings.chroma_persist_dir))
        table.add_row("Chroma Collection", self.settings.chroma_collection_name)
        table.add_row("LLM Provider", f"{self.settings.llm_provider} ({self.settings.llm_model})")
        table.add_row("Embedding Model", self.settings.embedding_model)
        table.add_row("Active Session ID", self.thread_id)
        self.console.print(table)

    def render_ingestion(self) -> None:
        """Run document ingestion pipeline and display per-document results."""
        self.console.print("[INFO] Running document ingestion (download, validate, extract)...")
        summary = run_ingestion_pipeline(settings=self.settings, max_tier=1)

        table = Table(title="Ingestion Summary", show_header=True, header_style="bold")
        table.add_column("Document ID", style="cyan", no_wrap=True)
        table.add_column("Download")
        table.add_column("Pages", justify="right")
        table.add_column("Table Pages", justify="right")
        table.add_column("Result")

        for record in summary.records:
            result_text = "OK" if not record.error else f"FAILED: {record.error}"
            table.add_row(
                record.doc_id,
                record.download_status,
                str(record.page_count),
                str(record.pages_with_tables),
                result_text,
            )

        self.console.print(table)
        self.console.print(
            f"[INFO] Completed: {summary.succeeded}/{summary.total_requested} documents succeeded."
        )

    def render_index(self) -> None:
        """Chunk processed JSON files and index embeddings into ChromaDB."""
        self.console.print("[INFO] Chunking documents and indexing into ChromaDB...")
        summary = self.qa_service.index_documents(reset=False)
        self.console.print(
            f"[INFO] Indexed {summary.chunks_indexed} chunks. "
            f"Total vectors in collection: {summary.total_vectors}."
        )

    def render_citations(self, citations: list) -> None:
        """Render source citations in a clean table."""
        if not citations:
            self.console.print("[SOURCES] None")
            return

        table = Table(title="Source Citations", show_header=True, header_style="bold")
        table.add_column("Document", style="cyan")
        table.add_column("Page", justify="right")
        table.add_column("Type")
        table.add_column("Excerpt")
        for cite in citations:
            table.add_row(
                cite.title,
                str(cite.page_number),
                cite.content_type,
                cite.snippet,
            )
        self.console.print(table)

    def handle_input(self, raw_input: str) -> bool:
        """Process a single line of user input. Returns False when user exits."""
        command = raw_input.strip()
        if not command:
            return True

        lowered = command.lower()
        if lowered in self.EXIT_COMMANDS:
            self.console.print("[INFO] Closing session.")
            return False
        if lowered == "help":
            self.render_help()
            return True
        if lowered == "status":
            self.render_status()
            return True
        if lowered == "ingest":
            self.render_ingestion()
            return True
        if lowered == "index":
            self.render_index()
            return True
        if lowered == "new":
            self.thread_id = f"cli-{uuid.uuid4().hex[:8]}"
            self.console.print(f"[INFO] Started new session: {self.thread_id}")
            return True
        if lowered == "eval":
            report = evaluate_retrieval(self.qa_service.retriever, k=5)
            self.console.print(
                f"[EVAL] Cases: {report.total_cases} | Hit@5: {report.hit_rate:.2%} | MRR: {report.mrr:.4f}"
            )
            return True
        if lowered.startswith("search "):
            query = command[7:].strip()
            citations = self.qa_service.search_only(query=query, k=5)
            self.render_citations(citations)
            return True
        if lowered == "clear":
            self.console.clear()
            return True

        response = self.qa_service.ask(question=command, thread_id=self.thread_id)
        self.console.print(Panel(response.answer, title="Answer", border_style="green"))
        self.render_citations(response.citations)
        return True

    def run(self) -> None:
        """Start the interactive question-answering loop."""
        self.render_banner()
        logger.info("CLI session started.")

        while True:
            try:
                user_input = self.console.input("\n[bold]Question > [/bold]")
            except (KeyboardInterrupt, EOFError):
                self.console.print("\n[INFO] Session interrupted. Exiting.")
                logger.info("CLI session interrupted by user.")
                break

            if not self.handle_input(user_input):
                break
