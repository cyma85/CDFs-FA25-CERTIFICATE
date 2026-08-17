import io
import re
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from pypdf import PdfReader
from docx import Document
from pptx import Presentation

from sentence_transformers import SentenceTransformer, util

from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle
)


# ============================================================
# STREAMLIT PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="CDF Lecture Compliance System",
    page_icon="📚",
    layout="wide"
)


# ============================================================
# AI MODEL
# ============================================================

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


@st.cache_resource
def load_model():

    return SentenceTransformer(MODEL_NAME)


# ============================================================
# FILE TEXT EXTRACTION
# ============================================================

def extract_text(uploaded_file):

    data = uploaded_file.getvalue()

    extension = Path(uploaded_file.name).suffix.lower()


    # ---------------- PDF ----------------

    if extension == ".pdf":

        reader = PdfReader(io.BytesIO(data))

        text = ""

        for page in reader.pages:

            page_text = page.extract_text()

            if page_text:

                text += page_text + "\n"

        return text


    # ---------------- DOCX ----------------

    elif extension == ".docx":

        document = Document(io.BytesIO(data))

        text = []


        for paragraph in document.paragraphs:

            if paragraph.text.strip():

                text.append(paragraph.text)


        # Extract tables

        for table in document.tables:

            for row in table.rows:

                row_text = []

                for cell in row.cells:

                    row_text.append(cell.text)


                text.append(" | ".join(row_text))


        return "\n".join(text)


    # ---------------- PPTX ----------------

    elif extension == ".pptx":

        presentation = Presentation(io.BytesIO(data))

        text = []


        for slide_number, slide in enumerate(
            presentation.slides,
            start=1
        ):

            slide_text = []


            for shape in slide.shapes:

                if hasattr(shape, "text"):

                    if shape.text.strip():

                        slide_text.append(shape.text)


            if slide_text:

                text.append(
                    f"Slide {slide_number}: "
                    + " ".join(slide_text)
                )


        return "\n".join(text)


    # ---------------- TXT / CSV / MD ----------------

    else:

        return data.decode(
            "utf-8",
            errors="ignore"
        )


# ============================================================
# CLEAN TEXT
# ============================================================

def clean_text(text):

    text = text.replace(
        "\x00",
        " "
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


# ============================================================
# SPLIT DOCUMENT INTO TOPICS
# ============================================================

def split_into_units(text):

    lines = []

    for line in text.splitlines():

        line = line.strip(
            " •\t-–"
        )

        if line:

            lines.append(line)


    # Keep meaningful lines

    units = []

    for line in lines:

        if len(line) >= 25:

            units.append(line)


    # If very few topics were found,
    # split by sentences.

    if len(units) < 5:

        sentences = re.split(
            r"(?<=[.!?])\s+",
            clean_text(text)
        )


        for sentence in sentences:

            sentence = sentence.strip()


            if len(sentence) >= 25:

                units.append(sentence)


    # Remove duplicates

    final_units = []

    seen = set()


    for unit in units:

        key = unit.lower()


        if key not in seen:

            seen.add(key)

            final_units.append(unit)


    return final_units


# ============================================================
# AI COMPARISON
# ============================================================

def compare_contents(
    cdf_units,
    lecture_units,
    topic_threshold
):

    model = load_model()


    # Generate embeddings

    cdf_embeddings = model.encode(
        cdf_units,
        convert_to_tensor=True,
        normalize_embeddings=True
    )


    lecture_embeddings = model.encode(
        lecture_units,
        convert_to_tensor=True,
        normalize_embeddings=True
    )


    # Calculate semantic similarity

    similarity_matrix = util.cos_sim(
        cdf_embeddings,
        lecture_embeddings
    ).cpu().numpy()


    results = []


    for i, cdf_topic in enumerate(cdf_units):

        best_match_index = int(
            np.argmax(
                similarity_matrix[i]
            )
        )


        score = (
            float(
                similarity_matrix[
                    i,
                    best_match_index
                ]
            )
            * 100
        )


        if score >= topic_threshold:

            status = "Covered"

        else:

            status = "Not Similar"


        results.append({

            "Approved CDF Content":
                cdf_topic,

            "Best Matching Lecture Content":
                lecture_units[
                    best_match_index
                ],

            "Similarity (%)":
                round(score, 1),

            "Status":
                status

        })


    results_df = pd.DataFrame(
        results
    )


    # Calculate coverage

    covered_topics = (
        results_df["Status"]
        == "Covered"
    ).sum()


    total_topics = len(
        results_df
    )


    if total_topics > 0:

        coverage = (
            covered_topics
            / total_topics
        ) * 100

    else:

        coverage = 0


    return (
        results_df,
        round(coverage, 1)
    )


# ============================================================
# PDF REPORT
# ============================================================

def create_pdf_report(
    faculty,
    course_code,
    course_title,
    semester,
    coverage,
    certificate_threshold,
    results_df
):

    buffer = io.BytesIO()


    document = SimpleDocTemplate(

        buffer,

        pagesize=A4,

        rightMargin=12 * mm,

        leftMargin=12 * mm,

        topMargin=12 * mm,

        bottomMargin=12 * mm

    )


    styles = getSampleStyleSheet()


    story = []


    story.append(

        Paragraph(
            "CDF–Lecture Content Compliance Report",
            styles["Title"]
        )

    )


    story.append(
        Spacer(
            1,
            8 * mm
        )
    )


    information = (

        f"<b>Faculty:</b> {faculty}<br/>"

        f"<b>Course:</b> "
        f"{course_code} – {course_title}<br/>"

        f"<b>Semester:</b> {semester}<br/>"

        f"<b>CDF Coverage:</b> "
        f"{coverage:.1f}%<br/>"

        f"<b>Required Coverage:</b> "
        f"{certificate_threshold}%"

    )


    story.append(

        Paragraph(
            information,
            styles["BodyText"]
        )

    )


    story.append(
        Spacer(
            1,
            6 * mm
        )
    )


    table_data = [

        [
            "#",
            "Approved CDF Content",
            "Best Lecture Match",
            "Similarity",
            "Status"
        ]

    ]


    for number, row in enumerate(
        results_df.itertuples(
            index=False
        ),
        start=1
    ):

        table_data.append(

            [

                number,

                Paragraph(
                    str(row[0]),
                    styles["BodyText"]
                ),

                Paragraph(
                    str(row[1]),
                    styles["BodyText"]
                ),

                f"{row[2]:.1f}%",

                row[3]

            ]

        )


    table = Table(

        table_data,

        colWidths=[
            8 * mm,
            58 * mm,
            78 * mm,
            22 * mm,
            28 * mm
        ],

        repeatRows=1

    )


    table.setStyle(

        TableStyle([

            (
                "BACKGROUND",
                (0, 0),
                (-1, 0),
                colors.lightgrey
            ),

            (
                "GRID",
                (0, 0),
                (-1, -1),
                0.4,
                colors.grey
            ),

            (
                "VALIGN",
                (0, 0),
                (-1, -1),
                "TOP"
            ),

            (
                "FONTSIZE",
                (0, 0),
                (-1, -1),
                7
            ),

            (
                "PADDING",
                (0, 0),
                (-1, -1),
                4
            )

        ])

    )


    story.append(table)


    document.build(story)


    buffer.seek(0)


    return buffer.getvalue()


# ============================================================
# APPLICATION TITLE
# ============================================================

st.title(
    "📚 CDF–Lecture Content Compliance System"
)

st.caption(
    "AI-based comparison of approved CDF contents "
    "and faculty lecture contents"
)


# ============================================================
# SIDEBAR SETTINGS
# ============================================================

with st.sidebar:

    st.header(
        "⚙️ Verification Settings"
    )


    certificate_threshold = st.slider(

        "Certificate Coverage Threshold (%)",

        min_value=50,

        max_value=100,

        value=90,

        step=1

    )


    topic_threshold = st.slider(

        "Topic Similarity Threshold (%)",

        min_value=50,

        max_value=100,

        value=80,

        step=1

    )


    st.info(

        "If the overall CDF coverage is equal to "
        "or greater than the certificate threshold, "
        "the course is certificate eligible."

    )


# ============================================================
# FILE UPLOAD
# ============================================================

st.header(
    "📂 Upload Documents"
)


column1, column2 = st.columns(2)


with column1:

    cdf_file = st.file_uploader(

        "Upload Approved CDF",

        type=[
            "pdf",
            "docx",
            "pptx",
            "txt",
            "md",
            "csv"
        ],

        key="cdf"

    )


with column2:

    lecture_file = st.file_uploader(

        "Upload Faculty Lecture Contents",

        type=[
            "pdf",
            "docx",
            "pptx",
            "txt",
            "md",
            "csv"
        ],

        key="lecture"

    )


# ============================================================
# COURSE INFORMATION
# ============================================================

st.header(
    "👨‍🏫 Course Information"
)


column1, column2, column3 = st.columns(3)


with column1:

    faculty = st.text_input(
        "Faculty Member"
    )


with column2:

    course_code = st.text_input(
        "Course Code"
    )


with column3:

    course_title = st.text_input(
        "Course Title"
    )


column1, column2 = st.columns(2)


with column1:

    department = st.text_input(
        "Department"
    )


with column2:

    semester = st.text_input(
        "Semester",
        placeholder="Fall 2026"
    )


# ============================================================
# ANALYZE BUTTON
# ============================================================

if st.button(

    "🚀 Analyze CDF vs Lecture Contents",

    type="primary",

    use_container_width=True

):


    if not cdf_file:

        st.error(
            "Please upload the approved CDF."
        )


    elif not lecture_file:

        st.error(
            "Please upload the faculty lecture contents."
        )


    elif not faculty:

        st.error(
            "Please enter faculty member name."
        )


    elif not course_code:

        st.error(
            "Please enter course code."
        )


    elif not course_title:

        st.error(
            "Please enter course title."
        )


    else:

        try:

            with st.spinner(
                "Reading documents and performing AI comparison..."
            ):


                cdf_text = clean_text(
                    extract_text(
                        cdf_file
                    )
                )


                lecture_text = clean_text(
                    extract_text(
                        lecture_file
                    )
                )


                cdf_units = split_into_units(
                    cdf_text
                )


                lecture_units = split_into_units(
                    lecture_text
                )


                if not cdf_units:

                    raise ValueError(
                        "No usable topics were found "
                        "in the approved CDF."
                    )


                if not lecture_units:

                    raise ValueError(
                        "No usable lecture content "
                        "was found."
                    )


                results_df, coverage = compare_contents(

                    cdf_units,

                    lecture_units,

                    topic_threshold

                )


                st.session_state[
                    "results"
                ] = results_df


                st.session_state[
                    "coverage"
                ] = coverage


                st.session_state[
                    "faculty"
                ] = faculty


                st.session_state[
                    "course_code"
                ] = course_code


                st.session_state[
                    "course_title"
                ] = course_title


                st.session_state[
                    "semester"
                ] = semester


                st.session_state[
                    "certificate_threshold"
                ] = certificate_threshold


            st.success(
                "Analysis completed successfully."
            )


        except Exception as error:

            st.error(
                f"Error: {error}"
            )


# ============================================================
# DISPLAY RESULTS
# ============================================================

if "results" in st.session_state:


    results_df = st.session_state[
        "results"
    ]


    coverage = st.session_state[
        "coverage"
    ]


    st.divider()


    st.header(
        "📊 Compliance Result"
    )


    column1, column2, column3 = st.columns(3)


    with column1:

        st.metric(
            "CDF Coverage",
            f"{coverage:.1f}%"
        )


    with column2:

        st.metric(
            "Total CDF Topics",
            len(results_df)
        )


    with column3:

        covered = (
            results_df["Status"]
            == "Covered"
        ).sum()


        st.metric(
            "Topics Covered",
            covered
        )


    # ========================================================
    # CERTIFICATE DECISION
    # ========================================================

    if coverage >= st.session_state[
        "certificate_threshold"
    ]:


        st.success(

            f"✅ CERTIFICATE ELIGIBLE — "
            f"{coverage:.1f}% coverage meets "
            f"the required "
            f"{st.session_state['certificate_threshold']}%."

        )


    else:


        st.error(

            f"❌ REVIEW REQUIRED — "
            f"{coverage:.1f}% coverage is below "
            f"the required "
            f"{st.session_state['certificate_threshold']}%."

        )


    # ========================================================
    # RESULTS TABLE
    # ========================================================

    st.subheader(
        "🔍 Topic-by-Topic Comparison"
    )


    def highlight_missing(row):

        if row["Status"] == "Not Similar":

            return [
                "background-color: #ffd6d6"
            ] * len(row)


        return [
            ""
        ] * len(row)


    st.dataframe(

        results_df.style.apply(
            highlight_missing,
            axis=1
        ),

        use_container_width=True,

        hide_index=True

    )


    # ========================================================
    # NON-SIMILAR CONTENT
    # ========================================================

    missing = results_df[
        results_df["Status"]
        == "Not Similar"
    ]


    if not missing.empty:


        st.subheader(
            "⚠️ Contents Requiring Review"
        )


        for _, row in missing.iterrows():

            st.warning(

                f"**Approved CDF:** "
                f"{row['Approved CDF Content']}\n\n"

                f"**Best Lecture Match:** "
                f"{row['Best Matching Lecture Content']}\n\n"

                f"**Similarity:** "
                f"{row['Similarity (%)']}%"

            )


    else:

        st.success(
            "All approved CDF topics meet the configured topic similarity threshold."
        )


    # ========================================================
    # CSV DOWNLOAD
    # ========================================================

    csv_data = results_df.to_csv(
        index=False
    ).encode("utf-8")


    st.download_button(

        "⬇️ Download CSV Report",

        data=csv_data,

        file_name=(
            f"{course_code}_"
            f"cdf_compliance.csv"
        ),

        mime="text/csv",

        use_container_width=True

    )


    # ========================================================
    # PDF REPORT
    # ========================================================

    pdf_data = create_pdf_report(

        faculty,

        course_code,

        course_title,

        semester,

        coverage,

        certificate_threshold,

        results_df

    )


    st.download_button(

        "⬇️ Download PDF Compliance Report",

        data=pdf_data,

        file_name=(
            f"{course_code}_"
            f"cdf_compliance_report.pdf"
        ),

        mime="application/pdf",

        use_container_width=True

    )


    # ========================================================
    # CERTIFICATE
    # ========================================================

    if coverage >= certificate_threshold:


        st.header(
            "🏆 Course Completion Certificate"
        )


        st.success(
            "The course meets the certificate requirement."
        )


        st.download_button(

            "🏆 Download Course Completion Certificate",

            data=pdf_data,

            file_name=(
                f"{course_code}_"
                f"course_completion_certificate.pdf"
            ),

            mime="application/pdf",

            type="primary",

            use_container_width=True

        )
