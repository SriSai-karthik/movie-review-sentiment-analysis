
import streamlit as st
import joblib
import base64

from pathlib import Path
from text_preprocessing import preprocess_text


# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Movie Review Sentiment Analysis",
    page_icon="🎬",
    layout="wide"
)


# --------------------------------------------------
# 2. FILE PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "sentiment_model.pkl"
BACKGROUND_PATH = BASE_DIR / "assets" / "theatre_background.jpg"


# --------------------------------------------------
# 3. LOAD BACKGROUND IMAGE
# --------------------------------------------------

def get_background():

    if BACKGROUND_PATH.exists():

        with open(BACKGROUND_PATH, "rb") as image_file:

            encoded_image = base64.b64encode(
                image_file.read()
            ).decode()

        return f"data:image/jpeg;base64,{encoded_image}"

    return None


background_image = get_background()


# --------------------------------------------------
# 4. LOAD TRAINED MODEL
# --------------------------------------------------

@st.cache_resource
def load_model():

    model_bundle = joblib.load(MODEL_PATH)

    vectorizer = model_bundle["vectorizer"]
    model = model_bundle["model"]

    return vectorizer, model


vectorizer, model = load_model()


# --------------------------------------------------
# 5. CUSTOM CSS AND PAGE DESIGN
# --------------------------------------------------

if background_image:

    background_style = f"""
        background-image:
            linear-gradient(
                rgba(5, 8, 20, 0.35),
                rgba(5, 8, 20, 0.45)
            ),
            url("{background_image}");

        background-size: cover;
        background-position: center;
        background-attachment: fixed;
        background-repeat: no-repeat;
    """

else:

    background_style = """
        background:
            radial-gradient(
                circle at top,
                #25294a 0%,
                #10121f 55%,
                #080b16 100%
            );
    """


st.markdown(
    f"""
    <style>

    /* FULL PAGE THEATRE BACKGROUND */

    [data-testid="stAppViewContainer"] {{
        {background_style}
    }}

    [data-testid="stMain"] {{
        background: transparent !important;
    }}

    [data-testid="stHeader"] {{
        background: transparent !important;
    }}


    /* MAIN DARK PANEL */

    [data-testid="stMainBlockContainer"] {{

        max-width: 1100px !important;

        padding: 2.5rem 3rem 1.5rem 3rem !important;

        margin-top: 2.5rem !important;
        margin-bottom: 2.5rem !important;

        background: rgba(7, 11, 25, 0.97) !important;

        border: 2px solid rgba(157, 139, 255, 0.75) !important;

        border-radius: 22px !important;

        box-shadow:
            0 0 25px rgba(117, 91, 255, 0.35),
            0 0 60px rgba(0, 0, 0, 0.75),
            0 25px 65px rgba(0, 0, 0, 0.85) !important;

    }}


    /* GENERAL TEXT */

    [data-testid="stMainBlockContainer"] p,
    [data-testid="stMainBlockContainer"] label,
    [data-testid="stMainBlockContainer"] h1,
    [data-testid="stMainBlockContainer"] h2,
    [data-testid="stMainBlockContainer"] h3 {{

        color: #F3F4FA;

    }}


    /* MAIN HEADING */

    .app-title {{

        font-size: 2.25rem;
        font-weight: 750;
        color: #FFFFFF;
        margin-bottom: 0.4rem;

    }}

    .app-title span {{
        color: #A78BFA;
    }}

    .app-description {{

        color: #C3C7D8;
        font-size: 1.05rem;
        margin-bottom: 1.5rem;

    }}


    /* REVIEW TEXT AREA */

    .stTextArea textarea {{

        background-color: #0C1226 !important;
        color: #FFFFFF !important;

        border: 1px solid #59627E !important;
        border-radius: 12px !important;

        font-size: 1rem !important;
        padding: 14px !important;

    }}

    .stTextArea textarea:focus {{

        border: 1px solid #9580F5 !important;
        box-shadow: 0 0 0 1px #9580F5 !important;

    }}

    .stTextArea textarea::placeholder {{
        color: #929BB2 !important;
    }}


    /* ANALYZE BUTTON */

    .stButton button {{

        width: 100%;
        min-height: 52px;

        background: linear-gradient(
            90deg,
            #7651E8,
            #5930D5
        ) !important;

        color: white !important;

        border: 1px solid #8062F0 !important;
        border-radius: 11px !important;

        font-size: 1.05rem !important;
        font-weight: 650 !important;

    }}

    .stButton button:hover {{

        background: linear-gradient(
            90deg,
            #8867F5,
            #6942E5
        ) !important;

        border-color: #A18BFF !important;

    }}


    /* PREDICTION RESULT */

    .result-card {{

        background: #141A2F;

        border: 1px solid rgba(145, 153, 190, 0.55);

        border-radius: 17px;

        padding: 22px;

        margin-top: 22px;

    }}

    .result-heading {{

        font-size: 1.35rem;
        font-weight: 700;
        color: #FFFFFF;
        margin-bottom: 18px;

    }}

    .prediction-title {{

        font-size: 1.9rem;
        font-weight: 750;
        margin-bottom: 5px;

    }}

    .prediction-description {{

        font-size: 1.05rem;
        color: #D0D4E1;
        line-height: 1.5;

    }}

    .positive-text {{
        color: #35D6A4;
    }}

    .negative-text {{
        color: #FF7180;
    }}


    /* PROBABILITY SECTION */

    .probability-heading {{

        font-size: 1.15rem;
        font-weight: 700;
        color: #FFFFFF;

        margin-top: 22px;
        margin-bottom: 16px;

    }}

    .probability-label {{

        font-size: 1rem;
        font-weight: 600;
        color: #F1F2F8;
        margin-bottom: 5px;

    }}

    .probability-value {{

        font-size: 1.7rem;
        font-weight: 750;
        margin-bottom: 10px;

    }}

    .progress-track {{

        height: 12px;
        background: #343C55;
        border-radius: 20px;
        overflow: hidden;

    }}

    .positive-bar {{

        height: 12px;
        background: #35D6A4;
        border-radius: 20px;

    }}

    .negative-bar {{

        height: 12px;
        background: #FF6477;
        border-radius: 20px;

    }}

    .probability-box {{

        background: #0C1327;
        border: 1px solid rgba(103, 116, 153, 0.45);
        border-radius: 12px;
        padding: 15px;

    }}


    /* PROBABILITY EXPLANATION */

    [data-testid="stCaptionContainer"] p {{
        color: #B8BED0 !important;
    }}


    /* FOOTER */

    .app-footer {{

        text-align: center;

        border-top: 1px solid rgba(139, 151, 190, 0.45);

        margin-top: 28px;
        padding-top: 17px;

        color: #E0E3EF;

    }}

    .creator-name {{

        font-size: 1.05rem;
        font-weight: 700;
        color: #FFFFFF;

    }}

    .footer-caption {{

        font-size: 0.9rem;
        color: #B8BED0;
        margin-top: 5px;

    }}


    /* MOBILE LAYOUT */

    @media (max-width: 768px) {{

        [data-testid="stMainBlockContainer"] {{

            padding: 1.5rem 1rem !important;
            margin: 0.5rem !important;
            border-radius: 15px !important;

        }}

        .app-title {{
            font-size: 1.7rem;
        }}

        .prediction-title {{
            font-size: 1.45rem;
        }}

    }}

    </style>
    """,
    unsafe_allow_html=True
)


# --------------------------------------------------
# 6. APPLICATION HEADER
# --------------------------------------------------

st.html(
    """
    <div class="app-title">
        🎬 Movie Review <span>Sentiment Analysis</span>
    </div>

    <div class="app-description">
        Enter a movie review below to find out whether
        the overall sentiment is positive or negative.
    </div>
    """
)


# --------------------------------------------------
# 7. USER INPUT
# --------------------------------------------------

st.subheader("💬 Enter Your Movie Review")

review = st.text_area(
    "Write or paste your review here:",
    height=125,
    placeholder=(
        "Example: The movie was amazing. "
        "The acting and storyline were excellent!"
    ),
    label_visibility="collapsed"
)


# --------------------------------------------------
# 8. SENTIMENT PREDICTION
# --------------------------------------------------

if st.button("✦  Analyze Sentiment", type="primary"):

    if not review.strip():

        st.warning("Please enter a movie review first.")

    else:

        with st.spinner("Analyzing your review..."):

            cleaned_review = preprocess_text(review)

            if not cleaned_review.strip():

                st.warning(
                    "The review does not contain enough usable text. "
                    "Please enter a more detailed review."
                )

            else:

                review_vector = vectorizer.transform(
                    [cleaned_review]
                )

                prediction = model.predict(
                    review_vector
                )[0]

                probabilities = model.predict_proba(
                    review_vector
                )[0]

                classes = list(model.classes_)

                positive_score = probabilities[
                    classes.index("positive")
                ]

                negative_score = probabilities[
                    classes.index("negative")
                ]

                positive_percentage = positive_score * 100
                negative_percentage = negative_score * 100

        if cleaned_review.strip():

            if prediction == "positive":

                prediction_title = "Positive Sentiment"

                prediction_description = (
                    "The model predicts that this movie review "
                    "expresses a positive opinion."
                )

                prediction_color = "positive-text"
                prediction_icon = "😊"

            else:

                prediction_title = "Negative Sentiment"

                prediction_description = (
                    "The model predicts that this movie review "
                    "expresses a negative opinion."
                )

                prediction_color = "negative-text"
                prediction_icon = "😞"


            # RENDER PREDICTION RESULT AS HTML

            st.html(
                f"""
                <div class="result-card">

                    <div class="result-heading">
                        📊 &nbsp; Prediction Result
                    </div>

                    <div style="
                        display: flex;
                        align-items: center;
                        gap: 24px;
                        padding: 8px 5px 18px 5px;
                    ">

                        <div style="
                            font-size: 3.6rem;
                            flex-shrink: 0;
                        ">
                            {prediction_icon}
                        </div>

                        <div>

                            <div class="prediction-title {prediction_color}">
                                {prediction_title}
                            </div>

                            <div class="prediction-description">
                                {prediction_description}
                            </div>

                        </div>

                    </div>

                    <div class="probability-heading">
                        ⚖️ &nbsp; Model-Estimated Probability Scores
                    </div>

                    <div style="
                        display: grid;
                        grid-template-columns: repeat(2, minmax(0, 1fr));
                        gap: 14px;
                    ">

                        <div class="probability-box">

                            <div class="probability-label">
                                Positive
                            </div>

                            <div class="probability-value positive-text">
                                {positive_percentage:.2f}%
                            </div>

                            <div class="progress-track">

                                <div class="positive-bar"
                                     style="width: {positive_percentage}%;">
                                </div>

                            </div>

                        </div>

                        <div class="probability-box">

                            <div class="probability-label">
                                Negative
                            </div>

                            <div class="probability-value negative-text">
                                {negative_percentage:.2f}%
                            </div>

                            <div class="progress-track">

                                <div class="negative-bar"
                                     style="width: {negative_percentage}%;">
                                </div>

                            </div>

                        </div>

                    </div>

                </div>
                """
            )

            st.caption(
                "These scores are the model's estimated probabilities, "
                "not guaranteed measures of prediction certainty."
            )


# --------------------------------------------------
# 9. FOOTER
# --------------------------------------------------

st.html(
    """
    <div class="app-footer">

        <div class="creator-name">
            Created by Sridhara Sri Sai Karthik
        </div>

        <div class="footer-caption">
            Movie Review Sentiment Analysis
            &nbsp; | &nbsp;
            TF-IDF + Logistic Regression
        </div>

    </div>
    """
)