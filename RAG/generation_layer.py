from langchain_openai import ChatOpenAI
from langchain_core.documents import Document
from typing import List
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableParallel, RunnableLambda, RunnablePassthrough, Runnable
from langchain_core.output_parsers import StrOutputParser
from pydantic import BaseModel
from sentence_transformers import CrossEncoder
import re

# retrieval confidence score
def retrieval_confidence(ranked: list[tuple]) -> float:
    """Top-1: 'was our single best chunk actually relevant?'"""
    return ranked[0][1] if ranked else 0.0  # top-1 score, no further maths

def re_rank(query: str, docs: List[Document], model: CrossEncoder, top_k=5) -> list[tuple[Document, float]]:
    """Re-rank documents based on their relevance to the query using a CrossEncoder."""
    # Ensure top_k is positive
    if top_k <= 0:
        raise ValueError("top_k must be positive")  
    # Predict scores for sentence pairs
    if not docs:
        return []
    pairs = [(query, d.page_content) for d in docs]
    scores = model.predict(pairs)          # already squashed
    ranked = sorted(zip(docs, scores), key=lambda p: p[1], reverse=True)[:top_k]
    return ranked

SYSTEM = """You are an assistant that answers strictly from the provided context.
Cite chunks with bracketed references like [1], [2].
If the context lacks the information, say so explicitly.
Output ONLY answer text with [n] markers — never JSON, never metadata.

Example:
Question: What is the capital of France?
Context:
[1] France is a country in Europe.
[2] Paris is the capital city of France.
Answer: The capital of France is Paris [2]."""

prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM),
    ("human", "Question: {question}\n\nContext:\n{context}"),
])

def format_docs(docs: List[Document]) -> str:
    """Numbered blocks — the SAME list the resolver will use."""
    return "\n\n".join(f"[{i}] {d.page_content}" for i, d in enumerate(docs, 1))

def resolve_citations(answer: str, ranked_docs: list[Document]) -> list[dict]:
    """Regex the [n] markers, resolve against the retained reranked list."""
    seen = []
    for n in (int(m) for m in re.findall(r"\[(\d+)\]", answer)):
        if n not in seen:
            seen.append(n)
    citations = []
    for n in seen:
        if 1 <= n <= len(ranked_docs):
            doc = ranked_docs[n - 1]
            m = doc.metadata
            citations.append({
                "number": n,
                "chunk_id": f"{m.get('source')}_{m.get('chunk_index')}",  # matches your _make_chunk_id
                "source": m.get("source"),
                "section_heading": m.get("section_heading"),
                "page_number": m.get("page_number"),
                "excerpt": doc.page_content,
            })
    return citations

def answer_with_citations(state: dict, llm) -> dict:
    ranked_docs = [d for d, _ in state["ranked"]]          # unpack pairs → docs
    context = format_docs(ranked_docs)
    answer = (prompt | llm | StrOutputParser()).invoke(
        {"context": context, "question": state["question"]}
    )
    return {
        "answer": answer,
        "citations": resolve_citations(answer, ranked_docs),
        "ranked": state["ranked"],       # carried for the scorer
        "question": state["question"],   # carried for the judge
    }

def refusal_response(ranked: list[tuple[Document, float]]) -> dict:
    return {
        "status": "insufficient_context",
        "found": [{"source": d.metadata.get("source"), "excerpt": d.page_content}
                  for d, _ in ranked[:3]],
        "note": "No chunk met the confidence threshold; verify these sources manually.",
    }

class CompletenessVerdict(BaseModel):
    addressed: bool
    missing_aspects: list[str] = []
    score: float  # 0.0–1.0

class CitationVerdict(BaseModel):
    number: int
    supported: bool
    reason: str

class VerificationReport(BaseModel):
    verdicts: list[CitationVerdict]  # one per citation
    completeness: CompletenessVerdict

JUDGE_SYSTEM = """You are a strict citation auditor. You receive a question, an
answer, and the exact chunk behind each [n] reference. For each citation, judge
ONLY whether that chunk supports the claim attached to it — judge evidence, not
style. Unsupported or overstated claims must be marked unsupported. Additionally
assess whether the answer addresses ALL parts of the question, reporting a
completeness score from 0.0 (ignores parts of the question) to 1.0 (fully addresses it)."""

judge_prompt = ChatPromptTemplate.from_messages([
    ("system", JUDGE_SYSTEM),
    ("human", "Question: {question}\n\nAnswer:\n{answer}\n\nCited evidence:\n{evidence}"),
])

def build_judge() -> Runnable:
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    return judge_prompt | llm.with_structured_output(VerificationReport)

def verify_citations(judge, question: str, answer: str, citations: list[dict]) -> VerificationReport:
    evidence = "\n\n".join(
        f"[{c['number']}] ({c['source']}): {c['excerpt']}" for c in citations
    )
    return judge.invoke({"question": question, "answer": answer, "evidence": evidence})

def composite_confidence_score(ranked, citations, verdicts, completeness) -> dict:
    """All inputs are 0–1; equal weights; per-component exposure.
    
    return a dictionary containing the composite score and its components.
    
    where composite = (retrieval + citation_coverage + completeness) / 3
    and the individual components are:

    - retrieval: the score of the top-ranked document (0–1)
    - citation_coverage: fraction of citations that are supported (0–1)
    - completeness: the completeness score from the judge (0–1)

    {
        "composite": float,
        "retrieval": float,
        "citation_coverage": float,
        "completeness": float,
    }
    """
    retrieval = retrieval_confidence(ranked)
    verdict_by_number = {v.number: v for v in verdicts}
    supported = sum(
        1 for c in citations
        if (v := verdict_by_number.get(c["number"])) is not None and v.supported
    )
    coverage = supported / len(citations) if citations else 0.0
    composite = (retrieval + coverage + completeness.score) / 3
    return {
        "composite": round(composite, 3),
        "retrieval": round(retrieval, 3),
        "citation_coverage": round(coverage, 3),
        "completeness": round(completeness.score, 3),
    }


# assembles the chain (once, at startup); the "ranked" key is added by the RunnableLambda inside it, which runs per request.
def build_rag_chain(retriever, rerank_model, llm, judge, threshold=0.4):
    """Builds a retrieval-augmented generation chain with citation verification.

    # Stage 0 — user's question arrives
    {"question": "What is the capital of France?"}

    # Stage 1 — RunnableParallel fans out retrieval
    {"question": "...", "docs": [Document, ...]}

    # Stage 2 — branch reranks, adds the scored pairs
    {"question": "...", "docs": [...], "ranked": [(doc, 0.83), ...]}
    …or, if below threshold, this is where it becomes the refusal payload instead

    # Stage 3 — answer_with_citations adds its outputs
    {"question", "docs", "ranked", "answer": "...Paris [2].", "citations": [...]}

    # Stage 4 — finish consumes everything, emits the response shape
    {"answer": ..., "citations": [...+verdicts], "confidence": {...}}
    
    """

    # branch handles the initial retrieval and citation generation
    # if ranked results are below the confidence threshold, exit early by returning refusal response
    def branch(state):
        ranked = re_rank(state["question"], state["docs"], rerank_model, top_k=5)
        if retrieval_confidence(ranked) < threshold:
            return refusal_response(ranked)
        return answer_with_citations({**state, "ranked": ranked}, llm)

    # finish handles the verification of citations and final scoring
    def finish(state):
        if state.get("status") == "insufficient_context":
            return state
        report = verify_citations(judge, state["question"], state["answer"], state["citations"])
        score = composite_confidence_score(
            state["ranked"], state["citations"], report.verdicts, report.completeness
        )
        verdict_by_number = {v.number: v for v in report.verdicts}   # join-by-key map
        merged = []
        for c in state["citations"]:
            verdict = verdict_by_number.get(c["number"])
            if verdict is None:
                # TODO: Add logging when verdict is None
                continue
            merged.append({**c, **verdict.model_dump()})
        return {"answer": state["answer"], "citations": merged, "confidence": score}

    # assemble the full RAG chain with branching and finishing steps
    return (
        RunnableParallel(question=RunnablePassthrough(), docs=retriever)
        | RunnableLambda(branch)
        | RunnableLambda(finish)
    )