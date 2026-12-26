# app.py

import streamlit as st

import rag


# --------------------------------------------------
# Page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Student Counselling Support Chatbot",
    page_icon="🎓",
    layout="wide"
)


# --------------------------------------------------
# Application title
# --------------------------------------------------

st.title("🎓 Student Counselling Support Chatbot")

st.write(
    "A student support chatbot that combines "
    "Retrieval-Augmented Generation (RAG) with "
    "ontology-based knowledge."
)

st.info(
    "This chatbot provides general student guidance. "
    "It is not a replacement for a professional counsellor, "
    "doctor or emergency service."
)


# --------------------------------------------------
# Sidebar settings
# --------------------------------------------------

st.sidebar.title("Settings")

use_ontology = st.sidebar.checkbox(
    "Enable ontology-based retrieval",
    value=True,
    help=(
        "When enabled, the system detects student concerns "
        "and gives an additional ranking preference to "
        "ontology-recommended documents."
    )
)

st.sidebar.markdown("---")

st.sidebar.subheader("System configuration")

st.sidebar.write(
    f"**Language model:** {rag.LLM}"
)

st.sidebar.write(
    f"**Embedding model:** {rag.EMBED}"
)

st.sidebar.write(
    f"**Minimum similarity:** {rag.MIN_SCORE}"
)

st.sidebar.write(
    f"**Ontology ranking bonus:** {rag.ONTOLOGY_BONUS}"
)

st.sidebar.write(
    f"**Top retrieved chunks:** {rag.TOP_K}"
)

st.sidebar.markdown("---")

st.sidebar.caption(
    "Crisis referral checks remain active even when "
    "ontology-based retrieval is disabled."
)


# --------------------------------------------------
# Load document index
# --------------------------------------------------

@st.cache_resource(show_spinner=False)
def load_document_index():

    return rag.build_index(
        size=180,
        overlap=40
    )


try:

    with st.spinner(
        "Loading knowledge documents and generating embeddings..."
    ):

        index = load_document_index()

    st.sidebar.success(
        f"Knowledge base loaded: {len(index[0])} chunks"
    )

except Exception as error:

    st.error(
        "The knowledge base could not be loaded."
    )

    st.code(str(error))

    st.warning(
        "Check that the docs folder and ontology.ttl "
        "file exist and that Ollama is running."
    )

    st.stop()


# --------------------------------------------------
# Initialise chat history
# --------------------------------------------------

if "messages" not in st.session_state:

    st.session_state.messages = []


# --------------------------------------------------
# Display evidence and ontology debug information
# --------------------------------------------------

def display_result(result):

    # ----------------------------------------------
    # Detected concerns
    # ----------------------------------------------

    concerns = result.get("concerns", [])

    if concerns:

        st.markdown("**Detected concerns:**")

        st.write(", ".join(concerns))

    # ----------------------------------------------
    # Retrieved evidence
    # ----------------------------------------------

    evidence = result.get("evidence", [])

    if evidence:

        with st.expander(
            "Sources and retrieved evidence",
            expanded=False
        ):

            for number, item in enumerate(evidence, start=1):

                st.markdown(
                    f"**Evidence {number}: {item['source']}**"
                )

                st.caption(
                    f"Type: {item.get('type', 'Not specified')} "
                    f"| Cosine similarity: {item['score']}"
                )

                st.write(item["text"])

                if number < len(evidence):
                    st.divider()

    # ----------------------------------------------
    # Ontology debug information
    # ----------------------------------------------

    debug = result.get("ontology_debug", {})

    if debug:

        with st.expander(
            "Ontology and retrieval ranking details",
            expanded=False
        ):

            st.subheader("1. Detected ontology concepts")

            detected = debug.get(
                "detected_concerns", []
            )

            if detected:

                for concern in detected:
                    st.write(f"- {concern}")

            else:

                st.write("No ontology concerns detected.")

            labels = debug.get(
                "concern_labels", []
            )

            if labels:

                st.write(
                    "**Concern labels:** "
                    + ", ".join(labels)
                )

            # --------------------------------------
            # Linked resources
            # --------------------------------------

            st.divider()

            st.subheader(
                "2. Ontology-linked recommended resources"
            )

            resources = debug.get(
                "linked_resources", []
            )

            if resources:

                st.dataframe(
                    resources,
                    use_container_width=True,
                    hide_index=True
                )

            else:

                referral_resources = debug.get(
                    "referral_resources", []
                )

                if referral_resources:

                    st.dataframe(
                        referral_resources,
                        use_container_width=True,
                        hide_index=True
                    )

                else:

                    st.write(
                        "No recommended resources were linked."
                    )

            # --------------------------------------
            # Preferred source files
            # --------------------------------------

            st.divider()

            st.subheader(
                "3. Ontology-preferred source files"
            )

            preferred_files = debug.get(
                "preferred_source_files", []
            )

            if preferred_files:

                for filename in preferred_files:
                    st.write(f"- {filename}")

            else:

                st.write(
                    "No preferred source files were identified."
                )

            # --------------------------------------
            # Ranking details
            # --------------------------------------

            st.divider()

            st.subheader(
                "4. Retrieval ranking calculation"
            )

            st.write(
                f"Minimum cosine similarity threshold: "
                f"**{debug.get('minimum_similarity_threshold', rag.MIN_SCORE)}**"
            )

            st.write(
                f"Ontology ranking bonus: "
                f"**{debug.get('ontology_bonus', rag.ONTOLOGY_BONUS)}**"
            )

            ranking_details = debug.get(
                "ranking_details", []
            )

            if ranking_details:

                st.caption(
                    "The following table shows the top four "
                    "ranked candidates. The ontology bonus "
                    "affects ranking, while the original cosine "
                    "similarity determines whether a candidate "
                    "passes the minimum threshold."
                )

                st.dataframe(
                    ranking_details,
                    use_container_width=True,
                    hide_index=True
                )

            else:

                st.write(
                    "Ranking details are not available "
                    "for this response."
                )


# --------------------------------------------------
# Display existing conversation
# --------------------------------------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        if message["role"] == "user":

            st.markdown(message["content"])

        else:

            st.markdown(message["content"])

            result = message.get("result")

            if result:
                display_result(result)


# --------------------------------------------------
# Chat input and response generation
# --------------------------------------------------

user_query = st.chat_input(
    "Enter your student support question..."
)


if user_query:

    # Save user message
    st.session_state.messages.append({
        "role": "user",
        "content": user_query
    })

    try:

        with st.spinner(
            "Analysing your question and generating a response..."
        ):

            result = rag.answer(
                query=user_query,
                index=index,
                use_ontology=use_ontology
            )

        # Save assistant response and evidence
        st.session_state.messages.append({
            "role": "assistant",
            "content": result["text"],
            "result": result
        })

        # Refresh to display the latest messages
        st.rerun()

    except Exception as error:

        st.error(
            "An error occurred while generating the response."
        )

        st.code(str(error))


# --------------------------------------------------
# Clear conversation
# --------------------------------------------------

if st.sidebar.button(
    "Clear conversation",
    use_container_width=True
):

    st.session_state.messages = []

    st.rerun()