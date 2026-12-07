import streamlit as st
from dotenv import load_dotenv
load_dotenv()
from src.intent_model import load_intent_model, predict_intent
from src.fraud_model import load_fraud_model, predict_transaction_risk
from src.sentiment import analyze_sentiment
from src.risk_rules import assess_query_risk
from src.rag_engine import BankingRAG
from src.database import save_interaction, recent_interactions
from src.config import DATA_DIR
import pandas as pd

st.set_page_config(page_title='Banking AI Support & Fraud Intelligence',page_icon='🏦',layout='wide')
st.title('🏦 AI-Powered Banking Support & Fraud Intelligence')
st.caption('NLP • Retrieval-Augmented Generation • Fraud Risk • Human-in-the-loop support')
@st.cache_resource
def resources(): return load_intent_model(),load_fraud_model(),BankingRAG()
try: intent_model,fraud_model,rag=resources()
except Exception as e:
    st.error(f'Model setup failed: {e}. Run `python train_models.py` and install requirements.'); st.stop()
page=st.sidebar.radio('Navigation',['Customer Support Assistant','Transaction Risk Check','Analytics','Project Information'])
if page=='Customer Support Assistant':
    st.subheader('Customer query analysis')
    query=st.text_area('Enter a customer query',placeholder='Example: I see a transaction of ₹10,000 I did not make.',height=110)
    if st.button('Analyze query',type='primary') and query.strip():
        intent=predict_intent(intent_model, query); sentiment=analyze_sentiment(query); risk,action=assess_query_risk(query,intent)
        with st.spinner('Searching banking policies and previous cases...'):
            try: hits=rag.retrieve(query,4,intent=intent); answer=rag.answer(query,hits,intent=intent)
            except Exception as e: hits=[]; answer=f'Knowledge retrieval is not ready: {e}. Please run `python build_knowledge_base.py`.'
        if risk=='High': st.error('HIGH RISK — Human fraud-team review required')
        elif risk=='Medium': st.warning('MEDIUM RISK — Additional verification recommended')
        else: st.success('LOW RISK — Standard support workflow')
        c1,c2,c3=st.columns(3); c1.metric('Predicted intent',intent); c2.metric('Sentiment',sentiment); c3.metric('Risk level',risk)
        st.markdown('### Suggested response'); st.write(answer)
        st.caption(f"Response engine: {getattr(rag, 'response_mode', 'grounded fallback')}")
        st.markdown('### Suggested next action'); st.write(action)
        st.markdown('### Retrieved evidence')
        for h in hits:
            with st.expander(f"{h['source']} · ranked relevance {h.get('rank_score', h['score']):.3f} · {h.get('category','General')}"):
                st.write(h['text'])
        save_interaction(query,intent,sentiment,risk,answer)
        st.info('Educational prototype: retrieved records and policy files are synthetic examples, not authoritative current bank policy. No live account, card, payment, refund or loan record is accessed or modified. A human agent must verify policy and approve actions.')
elif page=='Transaction Risk Check':
    st.subheader('Transaction risk prediction')
    st.info('The leakage-aware model uses transaction amount, hour of day and day of week. Suspicious flags and categorical fields that directly revealed synthetic labels were excluded from model training.')
    with st.form('txn'):
        a,b,c=st.columns(3)
        amount=a.number_input('Amount (₹)',min_value=0.0,value=10000.0)
        hour=b.slider('Hour of day',0,23,12)
        day=c.selectbox('Day of week',['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday'])
        submitted=st.form_submit_button('Predict risk',type='primary')
    if submitted:
        prob,level=predict_transaction_risk(fraud_model,amount,hour,day=day)
        st.metric('Predicted fraud probability',f'{prob:.1%}'); st.metric('Risk category',level)
        st.write('Suggested action: '+('Escalate immediately for manual fraud review; contact the customer using verified channels.' if level=='High' else 'Apply additional verification and monitor.' if level=='Medium' else 'Continue standard monitoring.'))
        st.caption('Prediction is a decision-support signal, not proof of fraud. Do not automatically decline or freeze a transaction.')
elif page=='Analytics':
    st.subheader('Dataset overview')
    tickets=pd.read_csv(DATA_DIR/'01_support_tickets.csv'); tx=pd.read_csv(DATA_DIR/'02_transactions.csv')
    x,y,z=st.columns(3); x.metric('Support tickets',len(tickets)); y.metric('Transactions',len(tx)); z.metric('Fraud rate',f"{tx.fraud_label.mean():.1%}")
    st.markdown('#### Ticket categories'); st.bar_chart(tickets.category.value_counts())
    st.markdown('#### Transaction fraud labels'); st.bar_chart(tx.fraud_label.value_counts().rename(index={0:'Legitimate',1:'Fraud'}))
    st.markdown('#### Recent analyzed queries')
    f1, f2 = st.columns(2)
    intent_filter = f1.selectbox('Filter by intent', ['All', 'Fraud/Unauthorized', 'Loan', 'KYC', 'Account Access', 'General'])
    risk_filter = f2.selectbox('Filter by risk', ['All', 'High', 'Medium', 'Low'])
    recent = pd.DataFrame(recent_interactions(intent=intent_filter, risk=risk_filter), columns=['Time','Query','Intent','Sentiment','Risk','Response'])
    if not recent.empty:
        st.dataframe(recent, use_container_width=True, hide_index=True)
    else:
        st.info('No customer queries have been analyzed in this session yet.')
    st.markdown('#### Leakage-aware model evaluation')
    import json
    intent_report=DATA_DIR.parent.parent/'models'/'intent_evaluation.json'
    fraud_report=DATA_DIR.parent.parent/'models'/'fraud_evaluation.json'
    if intent_report.exists() and fraud_report.exists():
        ir=json.loads(intent_report.read_text(encoding='utf-8')); fr=json.loads(fraud_report.read_text(encoding='utf-8'))
        m1,m2,m3=st.columns(3); m1.metric('NLP grouped accuracy',f"{ir['accuracy']:.1%}"); m2.metric('Fraud holdout accuracy',f"{fr['accuracy']:.1%}"); m3.metric('Fraud ROC-AUC',f"{fr['roc_auc']:.3f}")
        st.caption('Metrics are from small synthetic datasets. See models/intent_evaluation.json and models/fraud_evaluation.json for full reports.')
        rag_report = DATA_DIR.parent.parent/'models'/'rag_evaluation.json'
        if rag_report.exists():
            rr=json.loads(rag_report.read_text(encoding='utf-8'))
            r1,r2=st.columns(2); r1.metric('RAG Recall@4', f"{rr['recall_at_k']:.1%}"); r2.metric('RAG MRR@4', f"{rr['mrr_at_k']:.3f}")
        else:
            st.info('Run python evaluate_rag.py after building the FAISS index to calculate retrieval Recall@4 and MRR@4.')
    else:
        st.warning('Run python train_models.py to generate model evaluation reports.')
else:
    st.markdown("""
    **Objective:** automate customer support responses, detect potential fraud cases and assist human agents.

    **Pipeline:** Customer query → NLP intent & sentiment → duplicate-aware FAISS retrieval → evidence-grounded response → risk assessment → suggested action.

    **Intent categories:** Fraud/Unauthorized, Loan, KYC, Account Access and General. General queries are curated synthetic examples because the supplied ticket file does not include that class.

    **Data:** synthetic customer tickets, labeled transactions, banking policy text files and QA pairs supplied with the project.

    **Model validation:** grouped NLP evaluation isolates normalized query templates; the fraud model excludes suspicious target-proxy fields and uses amount, hour and day of week. **Limitations:** datasets are synthetic and small; retrieval similarity is not answer accuracy; risk scores are not production fraud decisions. No live banking integrations are included.
    """)
