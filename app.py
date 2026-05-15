import joblib
import pandas as pd
import streamlit as st
from openai import OpenAI


MODEL_PATH = "fraud_model.pkl"
OPENAI_MODEL = "gpt-4.1-mini"


st.set_page_config(
    page_title="AI Fraud Detection",
    page_icon="card",
    layout="wide",
)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


def build_transaction_context(transaction, probability=None, prediction=None):
    verdict = "not analyzed"
    if prediction is not None and probability is not None:
        verdict = "fraud" if prediction == 1 else "legitimate"
        verdict = f"{verdict}, fraud probability {probability:.2%}"

    return (
        f"Current transaction: step={transaction['step']}, "
        f"type={transaction['type']}, amount={transaction['amount']:.2f}, "
        f"origin old balance={transaction['oldbalanceOrg']:.2f}, "
        f"origin new balance={transaction['newbalanceOrig']:.2f}, "
        f"destination old balance={transaction['oldbalanceDest']:.2f}, "
        f"destination new balance={transaction['newbalanceDest']:.2f}. "
        f"Model result: {verdict}."
    )


def local_security_answer(question, transaction, probability=None, prediction=None):
    q = question.lower()
    flags = []

    if transaction["type"] in {"TRANSFER", "CASH_OUT"}:
        flags.append("The transaction type is high risk because many fraud cases use TRANSFER or CASH_OUT.")
    if transaction["amount"] >= 200000:
        flags.append("The amount is unusually large and should receive stronger verification.")
    if transaction["oldbalanceOrg"] > 0 and transaction["newbalanceOrig"] == 0:
        flags.append("The origin account is drained to zero, which is a common fraud pattern.")
    if transaction["amount"] > transaction["oldbalanceOrg"] and transaction["oldbalanceOrg"] > 0:
        flags.append("The amount is greater than the origin balance, so balance consistency should be reviewed.")
    if transaction["oldbalanceDest"] == 0 and transaction["newbalanceDest"] == 0 and transaction["type"] in {"TRANSFER", "CASH_OUT"}:
        flags.append("The destination balance does not change even though money moved, which can indicate suspicious data behavior.")

    if not flags:
        flags.append("No obvious rule-based red flags are visible, but monitor velocity, device, location, and account history.")

    if prediction is not None and probability is not None:
        result_line = f"The model classified this transaction as {'fraud' if prediction == 1 else 'legitimate'} with {probability:.2%} fraud probability."
    else:
        result_line = "Analyze the transaction first to include the model's fraud probability in this answer."

    if any(term in q for term in ["prevent", "secure", "security", "protect", "stop"]):
        guidance = (
            "Recommended controls: require step-up authentication for high-risk transfers, hold suspicious payouts for manual review, "
            "alert the customer in real time, verify destination accounts, and apply velocity limits across account, device, and IP."
        )
    elif any(term in q for term in ["why", "reason", "suspicious", "fraud"]):
        guidance = "The strongest fraud indicators are transaction type, unusually large amount, account-draining behavior, and inconsistent balances."
    elif any(term in q for term in ["explain", "model", "probability"]):
        guidance = "The model estimates risk from transaction amount, balance movement, transaction type, and time step patterns learned during training."
    else:
        guidance = (
            "For fraud-transaction security, combine model risk with business rules, customer confirmation, audit logging, and analyst review queues."
        )

    return f"{result_line}\n\nKey checks:\n- " + "\n- ".join(flags) + f"\n\n{guidance}"


def genai_security_answer(api_key, question, transaction, probability=None, prediction=None):
    if not api_key:
        return local_security_answer(question, transaction, probability, prediction)

    client = OpenAI(api_key=api_key)
    context = build_transaction_context(transaction, probability, prediction)
    response = client.responses.create(
        model=OPENAI_MODEL,
        instructions=(
            "You are a banking fraud security assistant inside a fraud detection dashboard. "
            "Give practical, defensive guidance only: fraud indicators, transaction review steps, customer protection, "
            "and security controls. Keep answers clear, concise, and useful for analysts. "
            "Do not provide advice for evading detection or committing fraud."
        ),
        input=f"{context}\n\nUser question: {question}",
        max_output_tokens=450,
        temperature=0.3,
    )
    return response.output_text


def transaction_to_frame(transaction):
    return pd.DataFrame([transaction])


try:
    model = load_model()
except Exception as exc:
    st.error(f"Could not load {MODEL_PATH}: {exc}")
    st.stop()


st.markdown(
    """
    <style>
    .stApp {
        background: #10131a;
        color: #f4f7fb;
    }
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    .stButton > button, .stFormSubmitButton > button {
        background: #d94949;
        color: white;
        border: 0;
        border-radius: 8px;
        min-height: 2.75rem;
        font-weight: 700;
    }
    .stButton > button:hover, .stFormSubmitButton > button:hover {
        background: #ef6b52;
        color: white;
        border: 0;
    }
    [data-testid="stMetricValue"] {
        color: #ffffff;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


if "last_transaction" not in st.session_state:
    st.session_state.last_transaction = {
        "step": 1,
        "type": "TRANSFER",
        "amount": 1000.0,
        "oldbalanceOrg": 1000.0,
        "newbalanceOrig": 0.0,
        "oldbalanceDest": 0.0,
        "newbalanceDest": 1000.0,
    }
if "last_prediction" not in st.session_state:
    st.session_state.last_prediction = None
if "last_probability" not in st.session_state:
    st.session_state.last_probability = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = [
        {
            "role": "assistant",
            "content": "Ask me about fraud indicators, security controls, or how to respond to a suspicious transaction.",
        }
    ]


with st.sidebar:
    st.header("Fraud Security Assistant")
    openai_api_key = st.text_input(
        "OpenAI API Key",
        type="password",
        help="Optional. Without a key, the app uses a local security guidance mode.",
    )
    st.caption("The chatbot is focused on defensive fraud review and transaction security.")
    st.divider()
    st.write("Use the form to score a transaction, then ask the chatbot how to secure or investigate it.")


st.title("AI Fraud Detection System")
st.markdown("Score suspicious transactions and get security-focused review guidance.")

left, right = st.columns((1.25, 1), gap="large")

with left:
    st.subheader("Transaction Input")
    with st.form("transaction_form"):
        step = st.slider("Transaction step", min_value=1, max_value=744, value=st.session_state.last_transaction["step"])
        txn_type = st.selectbox(
            "Transaction type",
            ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"],
            index=["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"].index(st.session_state.last_transaction["type"]),
        )
        amount = st.number_input("Transaction amount", min_value=0.0, max_value=100000000.0, value=st.session_state.last_transaction["amount"], format="%.2f")
        oldbalanceOrg = st.number_input("Origin old balance", min_value=0.0, value=st.session_state.last_transaction["oldbalanceOrg"], format="%.2f")
        newbalanceOrig = st.number_input("Origin new balance", min_value=0.0, value=st.session_state.last_transaction["newbalanceOrig"], format="%.2f")
        oldbalanceDest = st.number_input("Destination old balance", min_value=0.0, value=st.session_state.last_transaction["oldbalanceDest"], format="%.2f")
        newbalanceDest = st.number_input("Destination new balance", min_value=0.0, value=st.session_state.last_transaction["newbalanceDest"], format="%.2f")

        submitted = st.form_submit_button("Analyze Transaction")

    current_transaction = {
        "step": step,
        "type": txn_type,
        "amount": amount,
        "oldbalanceOrg": oldbalanceOrg,
        "newbalanceOrig": newbalanceOrig,
        "oldbalanceDest": oldbalanceDest,
        "newbalanceDest": newbalanceDest,
    }

    if submitted:
        st.session_state.last_transaction = current_transaction
        with st.spinner("Evaluating transaction risk..."):
            prediction = int(model.predict(transaction_to_frame(current_transaction))[0])
            probability = float(model.predict_proba(transaction_to_frame(current_transaction))[0][1])

        st.session_state.last_prediction = prediction
        st.session_state.last_probability = probability

    prediction = st.session_state.last_prediction
    probability = st.session_state.last_probability

    st.divider()
    if prediction is None:
        st.info("Submit the transaction to see the fraud score.")
    else:
        status_text = "Fraud Detected" if prediction == 1 else "Legitimate Transaction"
        st.subheader(status_text)
        st.metric("Fraud Probability", f"{probability:.2%}")
        st.progress(max(0.0, min(1.0, probability)))

        if prediction == 1:
            st.error("Security action: pause the transaction, verify the customer, and route it to manual review.")
        elif probability >= 0.35:
            st.warning("Security action: monitor closely and consider step-up verification.")
        else:
            st.success("Security action: low model risk, but keep normal monitoring active.")

        st.table(
            pd.DataFrame(
                {
                    "Feature": [
                        "Transaction step",
                        "Transaction type",
                        "Amount",
                        "Origin old balance",
                        "Origin new balance",
                        "Destination old balance",
                        "Destination new balance",
                    ],
                    "Value": [
                        st.session_state.last_transaction["step"],
                        st.session_state.last_transaction["type"],
                        f"${st.session_state.last_transaction['amount']:,.2f}",
                        f"${st.session_state.last_transaction['oldbalanceOrg']:,.2f}",
                        f"${st.session_state.last_transaction['newbalanceOrig']:,.2f}",
                        f"${st.session_state.last_transaction['oldbalanceDest']:,.2f}",
                        f"${st.session_state.last_transaction['newbalanceDest']:,.2f}",
                    ],
                }
            )
        )

with right:
    st.subheader("GenAI Security Chatbot")
    mode = "OpenAI GenAI" if openai_api_key else "Local guidance"
    st.caption(f"Mode: {mode}")

    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.write(message["content"])

    question = st.chat_input("Ask about fraud security, controls, or this transaction")
    if question:
        st.session_state.chat_history.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.write(question)

        with st.chat_message("assistant"):
            with st.spinner("Preparing security guidance..."):
                try:
                    answer = genai_security_answer(
                        openai_api_key,
                        question,
                        st.session_state.last_transaction,
                        st.session_state.last_probability,
                        st.session_state.last_prediction,
                    )
                except Exception as exc:
                    answer = (
                        f"The GenAI service could not answer right now: {exc}\n\n"
                        + local_security_answer(
                            question,
                            st.session_state.last_transaction,
                            st.session_state.last_probability,
                            st.session_state.last_prediction,
                        )
                    )
                st.write(answer)
        st.session_state.chat_history.append({"role": "assistant", "content": answer})


st.divider()
st.caption("Built with Streamlit, scikit-learn, joblib, and OpenAI. Chatbot responses are for defensive fraud review support.")
