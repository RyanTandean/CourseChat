# STREAMLIT FRONT END
# Most important thing to understand: 
# the script app.py reruns from top to bottom on every single user interaction,
# unlike React. To maintain variables, we have a st.session_state

import streamlit as st
import os
# rag.retriever and rag.ingest are imported where they are used. They load PyTorch and
# the embedding model, which left the page blank for many seconds before anything showed.
from rag.history import load_history, save_history, clear_history, list_courses, list_files, delete_file
from rag.storage import bucket
from rag.study import store as study_store, views as study_views
import tempfile
import re
from rag.config import DEMO_MODE, PDF_STORAGE_PATH

# strip_markdown is currently unused — was previously used to flatten excerpt text
# before passing to st.caption(). Replaced with st.markdown() so pymupdf4llm's
# extracted formatting (bullets, bold, headers) renders correctly in the sources panel.
# Kept here in case plain-text excerpts are needed elsewhere later.
# def strip_markdown(text: str) -> str:
#     text = re.sub(r'\*+', '', text)
#     text = re.sub(r'#+\s', '', text)
#     text = re.sub(r'\[([^\]]+)\]\([^\)]+\)', r'\1', text)
#     text = re.sub(r'`+', '', text)
#     text = re.sub(r'<[^>]+>', '', text)
#     text = re.sub(r'\n{2,}', ' ', text)
#     return text.strip()

############### LaTeX delimiter normalisation ####################
#
# Why this exists:
# Streamlit's st.markdown has BUILT-IN KaTeX rendering
# (KaTeX) = JS lib that converts LaTeX math notation into visual HTML/CSS math symbols in a browser
# It recognises two delimiter styles:
#   $...$   — inline math   (e.g.  $x^2 + y^2 = r^2$)
#   $$...$$  — block/display math  (e.g.  $$\int_0^\infty e^{-x} dx = 1$$)
#
# The problem: LLMs trained on LaTeX documents often produce a DIFFERENT
# delimiter style — the native LaTeX convention:
#   \(...\)  — inline math
#   \[...\]  — display/block math
#
# Streamlit does NOT recognise \(...\) or \[...\], so they render as raw text
# with backslashes and parentheses instead of rendered equations.
#
# The fix is a preprocessing step: convert \(...\) → $...$ and \[...\] → $$...$$
# before passing the string to st.markdown. 
# This happens entirely in Python so no JavaScript injection, no iframes, no hacks.
#
# Regex breakdown for INLINE: re.sub(r'\\\((.+?)\\\)', r'$\1$', text, flags=re.DOTALL)
#   \\\(     — matches a literal \( in the string  (two backslashes: one to escape
#              the regex engine, one for the Python string literal)
#   (.+?)    — capture group: the actual math content, non-greedy so it stops
#              at the FIRST \) rather than consuming everything up to the last one
#   \\\)     — matches a literal \)
#   r'$\1$'  — replacement: wraps the captured group in Streamlit's $...$ delimiters
#   re.DOTALL — makes . match newlines too, so multi-line inline expressions work
#
# Regex breakdown for BLOCK: re.sub(r'\\\[(.+?)\\\]', r'$$\1$$', text, flags=re.DOTALL)
#   Same idea but with \[...\] → $$...$$
#   Block math is typically multi-line (e.g. a matrix), so re.DOTALL is critical.
#
# Order matters: process block delimiters BEFORE inline. If you did inline first
# and the text contained something like \[\frac{1}{2}\], the \( inside \frac
# would not actually be a delimiter, but doing block first avoids any ambiguity.
#
# Reference: https://docs.streamlit.io/develop/api-reference/text/st.latex
# (st.markdown uses the same underlying KaTeX renderer as st.latex)
#
# Why not just prompt the LLM to use custom delimiters to match streamlit's format?
# Most likely, models have seen vast amounts of documents using default LaTeX rendering,
# It might be more prone to making more mistakes if we forced it to use a abnormal format
# Takeaway: If you can handle it deterministically in code, don't rely on the model to do it consistently.
#           Models are good at reasoning and language, not rigidly following formatting and strict conditions.

def normalise_latex(text: str) -> str:
    """Convert LLM-style LaTeX delimiters to Streamlit-compatible delimiters.

    LLMs trained on academic text commonly output:
        \\[...\\]  for display/block math
        \\(...\\)  for inline math

    Streamlit's st.markdown KaTeX renderer expects:
        $$...$$   for display/block math
        $...$     for inline math

    This function converts between the two styles so math renders
    correctly without any JavaScript or custom components.
    """
    # Step 1: block math — \[...\] → $$...$$
    # Must run before inline so that any \( sequences inside a block
    # expression are not accidentally matched as inline delimiters.
    text = re.sub(r'\\\[(.+?)\\\]', r'$$\1$$', text, flags=re.DOTALL)

    # Step 2: inline math — \(...\) → $...$
    text = re.sub(r'\\\((.+?)\\\)', r'$\1$', text, flags=re.DOTALL)

    return text

######## Page image rendering ##############################
#
# The sources panel shows the actual PDF page a retrieved chunk came from.
# This gives the user visual context — they can see the original layout,
# diagrams, and any equations that weren't captured as text.
#
# How it works:
#   1. Every chunk in ChromaDB has metadata: {source: filename, page: n}
#   2. At ingest time, the PDF is saved to data/notes/<filename>
#   3. At query time, we open that PDF with fitz, render the specific page
#      to a pixmap (an in-memory image), convert to PNG bytes, and pass to
#      st.image() which displays it inline in the sources expander.
#
# fitz.Matrix(zoom, zoom): a transformation matrix that scales the render.
#   zoom=2 means 2x the native PDF resolution (72 DPI → 144 DPI).
#   Higher zoom = sharper image but larger bytes. 2x is a good balance.
#
# Deployment note: this requires the PDF to be on the local filesystem.
# For production deployment on ephemeral hosts (Render, Streamlit Cloud),
# replace the fitz.open(pdf_path) with an S3 fetch and store the object
# key in chunk metadata instead of the local filename.

def render_pdf_page(source_filename: str, page_number: int) -> bytes | None:
    """Render a specific PDF page to PNG bytes for display with st.image().

    Tries the local data/notes/ cache first. If the file isn't there (e.g. after
    a Streamlit Cloud restart wiped the filesystem), fetches from Supabase Storage
    and caches it locally so subsequent pages of the same PDF are fast.

    Args:
        source_filename: the PDF filename as stored in chunk metadata (e.g. "Enumeration-1.pdf")
        page_number:     1-indexed page number from chunk metadata

    Returns:
        PNG image bytes, or None if the PDF can't be found or rendering fails.
        Callers should check for None and skip st.image() gracefully.
    """
    import fitz  # PyMuPDF — slow to load, so only when a page is shown

    pdf_path = os.path.join(PDF_STORAGE_PATH, source_filename)

    # fetch from Supabase Storage if not cached locally
    if not os.path.exists(pdf_path):
        try:
            pdf_bytes = bucket().download(source_filename)
            os.makedirs(PDF_STORAGE_PATH, exist_ok=True)
            with open(pdf_path, "wb") as f:
                f.write(pdf_bytes)
        except Exception as e:
            print(f"[page render] could not fetch {source_filename} from Storage: {e}")
            return None

    try:
        doc    = fitz.open(pdf_path)
        page   = doc[page_number - 1]  # fitz is 0-indexed
        zoom   = 1.5
        matrix = fitz.Matrix(zoom, zoom)
        pixmap = page.get_pixmap(matrix=matrix)
        image_bytes = pixmap.tobytes("png")
        doc.close()
        return image_bytes

    except Exception as e:
        print(f"[page render] {source_filename} page {page_number} could not be rendered: {e}")
        return None


##################### Page Config + CSS injection ############################
# Runs once every rerun, sets the overall styling
st.set_page_config(
    page_title="CourseChat",
    page_icon="📖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Colours live in .streamlit/config.toml so that light and dark mode both work.
# This only sets the reading width and fixes the places where text was too faint.
st.markdown("""
<style>
    [data-testid="stMainBlockContainer"] { max-width: 60rem; padding-top: 4rem; }
    button[data-testid="stBaseButton-segmented_controlActive"] {
        background-color: #237a64 !important; border-color: #237a64 !important; color: #ffffff !important;
    }
    /* Streamlit fades captions to a grey that is too light to read comfortably */
    [data-testid="stCaptionContainer"] { color: inherit !important; opacity: 0.78; }
    [data-testid="stMarkdownContainer"] blockquote { color: inherit; opacity: 1; }
    button[data-testid="stBaseButton-segmented_controlActive"] p { font-weight: 600; }
</style>
""", unsafe_allow_html=True)

######### session state ################
# 
# "if not in" pattern:
# On the first run, these components get set and 
# "if not in" checks if they already exist on each rerun, which is how state
# survices across interactions
# 

# which course is selected
if "active_course" not in st.session_state:
    st.session_state.active_course = None
# cached agent instances
if "agents" not in st.session_state:
    st.session_state.agents = {}
# list of courses, for course sidebar
if "courses" not in st.session_state:
    st.session_state.courses = list_courses()
    # with a single course there is nothing to choose
    if st.session_state.active_course is None and len(st.session_state.courses) == 1:
        st.session_state.active_course = st.session_state.courses[0]

################# helpers #######################
def get_agent(course_name: str):
    """Return the cached (agent, db) pair for a course, building it if necessary.

    build_chain() is expensive — it loads the ChromaDB index from disk, initializes
    the HuggingFace embedding model, and creates the Groq LLM connection. Streamlit
    reruns app.py from top to bottom on every interaction, so without this cache,
    build_chain() would be called on every keypress and message.

    st.session_state.agents acts as a per-session cache: the first call for a given
    course pays the build cost; every subsequent call returns the already-built objects
    instantly. The cache lives for the duration of the browser session and is cleared
    on page refresh.

    Returns (None, None) if build_chain() fails (corrupted ChromaDB, embedding model
    download failure, missing API key, etc.) — callers must check for None.
    """
    if course_name not in st.session_state.agents:
        try:
            with st.spinner("Loading the assistant. The first time can take a minute..."):
                from rag.retriever import build_chain
                agent, db = build_chain(collection_name=course_name)
            st.session_state.agents[course_name] = (agent, db)
        except Exception as e:
            # build_chain can fail if:
            #   - ChromaDB files are corrupted or locked
            #   - HuggingFace embedding model fails to download (no internet, cache issue)
            #   - GROQ_API_KEY is missing from .env
            # return (None, None) so the caller can still unpack two values and show a user-facing error instead of crashing
            st.error(f"Could not load {course_name}. Check that the course is indexed and your API key is set. Details: {e}")
            return None, None
    return st.session_state.agents[course_name]

def switch_course(course_name: str):
    st.session_state.active_course = course_name

def forget_study_data(course_name: str, filename: str | None = None):
    """Delete sections, questions and answers along with the notes they came from."""
    study_views.forget_passages(course_name)
    st.session_state.pop("practice", None)
    try:
        study_store.delete_study_data(course_name, filename)
    except Exception as e:
        print(f"[study] could not delete study data for {course_name}: {e}")

def delete_course(course_name: str):
    clear_history(course_name)
    forget_study_data(course_name)
    try:
        import psycopg
        conn = psycopg.connect(os.getenv("SUPABASE_DB_URL", ""))
        cur = conn.cursor()
        # delete all embeddings then the collection row
        cur.execute(
            """
            DELETE FROM langchain_pg_embedding e
            USING langchain_pg_collection c
            WHERE e.collection_id = c.uuid AND c.name = %s
            """,
            (course_name,)
        )
        cur.execute("DELETE FROM langchain_pg_collection WHERE name = %s", (course_name,))
        conn.commit()
        cur.close()
        conn.close()
    except Exception as e:
        print(f"[delete_course] could not delete collection for {course_name}: {e}")
    if course_name in st.session_state.agents:
        del st.session_state.agents[course_name]
    st.session_state.courses = [c for c in st.session_state.courses if c != course_name]
    if st.session_state.active_course == course_name:
        st.session_state.active_course = None

############## sidebar #############

@st.dialog("Delete course?")
def confirm_delete_course(course: str):
    st.markdown(f"This deletes **{course}**: its notes, questions, answers and chat. You can't undo it.")
    if st.button("Delete course", type="primary"):
        delete_course(course)
        st.rerun()

@st.dialog("Remove file?")
def confirm_remove_file(course: str, filename: str):
    st.markdown(f"This removes **{filename}** from {course}, with its questions and answers. You can't undo it.")
    if st.button("Remove file", type="primary"):
        delete_file(course, filename)
        forget_study_data(course, filename)
        # evict the cached agent, which still points to the old collection
        st.session_state.agents.pop(course, None)
        st.rerun()

def add_notes():
    """The upload form. Uses a form so typing a name does not rerun the page."""
    with st.form("add_notes", border=False):
        new_course = st.text_input(
            "Course name", placeholder="e.g. CS241", value=st.session_state.active_course or "",
            help="Use an existing course's name to add files to it."
        ).strip()
        uploaded_files = st.file_uploader("Notes (PDF)", type=["pdf"], accept_multiple_files=True)
        # on: a vision model describes embedded images (equations, diagrams) — slower
        # off: image placeholders stay in the index — faster, fine for non-math PDFs
        use_vision = st.checkbox(
            "Read equations in images",
            value=True,
            help="Adds about 2 seconds per image. Turn it off for notes without maths."
        )
        submitted = st.form_submit_button("Upload", type="primary", width="stretch")

    if not submitted:
        return
    if not new_course:
        st.error("Enter a course name first.")
        return
    if not uploaded_files:
        st.error("Choose at least one PDF.")
        return

    failed, skipped = [], []
    with st.spinner(f"Reading {len(uploaded_files)} file(s). This can take a few minutes..."):
        from rag.ingest import ingest_pdf
        for uploaded_file in uploaded_files:
            tmp_path = None
            try:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                    tmp.write(uploaded_file.read())
                    tmp_path = tmp.name
                _, was_skipped, _ = ingest_pdf(
                    tmp_path, collection_name=new_course,
                    original_filename=uploaded_file.name, use_vision=use_vision
                )
                if was_skipped:
                    skipped.append(uploaded_file.name)
            except Exception as e:
                failed.append((uploaded_file.name, str(e)))
            finally:
                if tmp_path and os.path.exists(tmp_path):
                    os.unlink(tmp_path)

    added = len(uploaded_files) - len(failed) - len(skipped)
    if new_course not in st.session_state.courses and (added or skipped):
        st.session_state.courses.append(new_course)
        save_history(new_course, [])
    study_views.forget_passages(new_course)
    for filename, error in failed:
        st.error(f"Could not add {filename}: {error}")
    if not failed:
        # shown after the rerun, which would otherwise wipe it
        st.session_state.notice = f"Added {added} file(s) to {new_course}." + (
            f" Skipped {', '.join(skipped)}, already in this course." if skipped else ""
        )
        switch_course(new_course)
        st.rerun()

with st.sidebar:
    st.markdown("## CourseChat")

    if st.session_state.courses:
        active = st.session_state.active_course
        chosen = st.radio(
            "Course", st.session_state.courses,
            index=st.session_state.courses.index(active) if active in st.session_state.courses else None
        )
        if chosen and chosen != active:
            switch_course(chosen)
            st.rerun()

    if not DEMO_MODE:
        with st.expander("Add notes", icon=":material/upload_file:", expanded=not st.session_state.courses):
            add_notes()

    if active_course := st.session_state.active_course:
        with st.expander("Manage course", icon=":material/settings:"):
            files = list_files(active_course)
            if not files:
                st.caption("No files yet.")
            for fname in files:
                st.markdown(fname)
                if not DEMO_MODE and st.button("Remove file", key=f"delfile_{fname}", help=f"Remove {fname}"):
                    confirm_remove_file(active_course, fname)
            if st.button("Clear chat", width="stretch"):
                clear_history(active_course)
                st.rerun()
            if not DEMO_MODE and st.button("Delete course", width="stretch"):
                confirm_delete_course(active_course)

####################### main panel ######################
# Today and Plan are the study loop (rag/study), Chat is the original assistant.
# The public demo only gets Chat: visitors share one course, so they would overwrite
# each other's answers and use up the model quota.
view = "Chat"
if st.session_state.active_course:
    st.title(st.session_state.active_course)
    if notice := st.session_state.pop("notice", None):
        st.success(notice)
    if not DEMO_MODE:
        view = st.segmented_control(
            "View", ["Today", "Plan", "Chat"], default="Today", required=True,
            key="view", label_visibility="collapsed"
        )

def show_sources(sources: list[dict], key: str):
    """List an answer's sources. Pages are drawn only on request, since each is slow."""
    with st.expander(f"Sources ({len(sources)})"):
        for i, src in enumerate(sources):
            section = f", {src['section']}" if src.get("section") else ""
            st.markdown(f"**{src['source']}**, page {src['page']}{section}")
            if src.get("excerpt"):
                # markdown keeps pymupdf4llm's bullets, bold and headers
                st.markdown(src["excerpt"])
            if st.toggle(f"Show page {src['page']}", key=f"page_{key}_{i}"):
                page_img = render_pdf_page(src["source"], src["page"])
                if page_img:
                    st.image(page_img, caption=f"{src['source']}, page {src['page']}", width="stretch")
                else:
                    st.caption("The page image is not available.")

# if no course selected, show welcome screen, otherwise show the chosen view
if st.session_state.active_course is None:
    st.title("Study from your own notes")
    st.markdown(
        "1. **Add notes** in the sidebar, as PDFs.\n"
        "2. **Set your exam date** and mark what you have covered.\n"
        "3. **Practise a little each day.** Every question shows the page it came from."
        if not DEMO_MODE else "Choose a course in the sidebar to ask questions about its notes."
    )
elif view != "Chat":
    study_views.render(st.session_state.active_course, view, normalise_latex, render_pdf_page)
else:
    course = st.session_state.active_course
    history = load_history(course)

    # empty conversation: offer questions to start with
    if not history:
        st.header("Ask about your notes")
        st.markdown("Answers come from the notes you uploaded, and show their sources.")
        with st.container(horizontal=True):
            for suggestion in ("Summarize the key concepts", "Explain an important definition", "Walk me through an example"):
                if st.button(suggestion):
                    st.session_state.suggestion = suggestion

    # render every past message on every rereun, for a conversation to "persist"
    for position, msg in enumerate(history):
        with st.chat_message(msg["role"]):
            # Normalise LaTeX delimiters before rendering so that math from
            # previous conversations displays correctly on reload.
            # User messages are passed through too — harmless if they contain
            # no math, and correct if they typed a \(...\) expression.
            st.markdown(normalise_latex(msg["content"]))
            if msg.get("sources"):
                show_sources(msg["sources"], key=f"{course}_{position}")

    # chat input
    # st.chat_input will be None most of the reruns that occur (clicking buttons that don't submit a user message)
    # Otherwise, this entire block runs
    typed = st.chat_input(f"Ask about {course}...")
    if prompt := typed or st.session_state.pop("suggestion", None):

        # technically renders user messages as markdown if possible before sending to LLM
        # I think it's fine as it is right now, but worth noting if theres problems on this side,
        # Possible edge cases: "it costs $5 and $10", remember st.markdown uses $ as delimiters
        with st.chat_message("user"):
            st.markdown(prompt)

        # Recall that agent is stateless, has no memory of previous calls so we need to
        # reconstruct the full convo every time by saving history and sending one huge message back to
        # the agent.
        #
        # Sliding window: cap the history sent to the agent at the most recent
        # HISTORY_WINDOW message pairs (user + assistant = 2 messages per pair).
        # This prevents the context window from growing unboundedly over long sessions
        # and keeps token usage stable. The full history is still saved to disk and
        # rendered in the UI — only the agent's input is trimmed.
        #
        # Why 10 pairs (20 messages)?
        # Study sessions are usually focused on one topic at a time. Referencing
        # context from more than 10 exchanges back is rare, and the tradeoff
        # (losing old context vs. hitting token limits / degraded answers) favours
        # the window. Increase HISTORY_WINDOW if your sessions are longer.
        HISTORY_WINDOW = 10  # message pairs to keep (1 pair = 1 user + 1 assistant)
        windowed_history = history[-(HISTORY_WINDOW * 2):]

        agent_messages = [
            {"role": msg["role"], "content": msg["content"]}
            for msg in windowed_history
            if msg["content"]  # older versions saved failed answers as empty messages
        ] + [{"role": "user", "content": prompt}]

        agent, db = get_agent(course)

        # get_agent returns (None, None) if build_chain failed — show error and bail out
        # rather than crashing with an AttributeError on agent.stream()
        if agent is None:
            st.error("Could not load the agent. Check your GROQ_API_KEY and that ChromaDB is intact.")
        else:
            with st.chat_message("assistant"):
                # st.empty() reserves a single fixed slot in the UI at this position.
                # Calling .markdown() on it overwrites the slot in place rather than
                # appending a new element below — like erasing a whiteboard and rewriting it.
                # Without this, each iteration of the streaming loop below would add a new
                # message bubble, leaving multiple partial copies of the response on screen.
                # With it, the user sees one message that updates as new content arrives.
                #
                # NOTE: this app does NOT do true token-by-token streaming. agent.stream()
                # yields full state snapshots at each agent step (human message → tool call
                # → final answer), not individual tokens. The placeholder is only written
                # once — on the final step when the complete response is ready. The st.empty()
                # pattern is kept here as scaffolding for if true streaming is added later.
                response_placeholder = st.empty()
                full_response = ""
                final_state = None
                # Remember agent.stream() generates a full snapshot of full agent state and the associated steps,
                # 1. Human message, 2. Agent call retrieve_context tool, add to state, 3. Agent produces final answer
                try:
                    for step in agent.stream(
                        {"messages": agent_messages},
                        stream_mode="values"
                    ):
                        final_state = step
                        last_msg = step["messages"][-1]

                        # filter intermediate steps, optionally could show it calling the tool but it isn't needed
                        if last_msg.type == "ai" and not last_msg.tool_calls:
                            full_response = last_msg.content
                            # Normalise delimiters on every streaming chunk so the math
                            # renders correctly as the response arrives, not just at the end.
                            # We normalise the full accumulated string each time rather than
                            # the delta chunk, because a delimiter like \( might arrive in
                            # one chunk and \) in the next — the regex needs the complete pair.
                            response_placeholder.markdown(normalise_latex(full_response))
                except Exception as e:
                    # agent.stream() can fail if:
                    #   - Groq API is down or rate-limited
                    #   - network connection dropped mid-stream
                    #   - the LLM returned a malformed response
                    # show a friendly error in the placeholder slot rather than a raw traceback
                    response_placeholder.error(f"Something went wrong while generating a response: {e}")
                    full_response = ""
                    final_state = None
                else:
                    if not full_response:
                        response_placeholder.error("The model returned an empty answer. Please try again.")
                        final_state = None

                sources = []
                if final_state:
                    # retriever.py returns the matching Documents as each tool message's
                    # artifact. The agent may search more than once, so read all of them,
                    # and list each page only once.
                    seen = set()
                    for msg in final_state["messages"]:
                        if msg.type != "tool" or not getattr(msg, "artifact", None):
                            continue
                        for doc in msg.artifact:
                            key = (doc.metadata.get("source"), doc.metadata.get("page"))
                            if key not in seen:
                                seen.add(key)
                                sources.append({
                                    "source": doc.metadata.get("source", "unknown"),
                                    "page": doc.metadata.get("page", "?"),
                                    "section": doc.metadata.get("section", ""),
                                    "excerpt": doc.page_content[:300].strip()
                                })

            # Append history — only for a real answer. Saving a failed turn would send
            # an empty assistant message back to the model on every later question.
            if full_response:
                history.append({"role": "user", "content": prompt})
                # Store the normalised version so that on reload, st.markdown renders
                # the already-converted $...$ delimiters rather than re-running the
                # conversion on \(...\) strings that would have been doubly converted.
                history.append({"role": "assistant", "content": normalise_latex(full_response), "sources": sources})
                save_history(course, history) # saving convo to disk as a JSON file
                st.rerun()  # draws the answer from history, with its sources
            # TODO: right now everything is being saved locally, should consider deploying, using the hosted options
            # Might be easier than I think since streamlit, ChromaDB, etc surely has options for this