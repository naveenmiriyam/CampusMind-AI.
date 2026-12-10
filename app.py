import os, io, hashlib
from pathlib import Path
import streamlit as st
import pandas as pd
from dotenv import load_dotenv
from rag_engine import RAG, load_data
from evaluate import evaluate
from sentence_transformers import SentenceTransformer
load_dotenv()
ROOT = Path(__file__).parent
st.set_page_config(page_title='CampusMind AI', page_icon='🎓', layout='wide')
@st.cache_resource
def encoder():
    return SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
@st.cache_resource
def engine(raw, name):
    f = io.BytesIO(raw); f.name = name
    return RAG(load_data(f), encoder())
with st.sidebar:
    st.title('🎓 CampusMind AI')
    st.caption('Dataset-grounded student assistant')
    page = st.radio('Workspace', ['Chat', 'Dataset', 'Evaluation'])
    key = st.text_input('Groq API key', value=os.getenv('GROQ_API_KEY',''), type='password')
    model = st.text_input('Groq model', os.getenv('GROQ_MODEL','llama-3.3-70b-versatile'))
    upload = st.file_uploader('Custom dataset', type=['csv','json'])
    k = st.slider('Retrieved records', 1, 8, 4)
    threshold = st.slider('Minimum cosine similarity', 0.0, 1.0, 0.30, 0.05)
    if st.button('Clear conversation'): st.session_state.messages = []
raw = upload.getvalue() if upload else (ROOT/'data/university_faq.csv').read_bytes()
name = upload.name if upload else 'university_faq.csv'
fingerprint = hashlib.sha256(raw).hexdigest()
if st.session_state.get('dataset_id') != fingerprint:
    st.session_state.dataset_id = fingerprint
    st.session_state.messages = []
try:
    rag = engine(raw,name)
except Exception as e:
    st.error(f'Dataset or embedding initialization failed: {e}'); st.stop()
st.title('CampusMind AI')
st.caption('Ask questions. Explore evidence. Get grounded answers.')
if not upload: st.info('Demonstration dataset: fictional university policies, not official university information.')
a,b,c = st.columns(3)
a.metric('Knowledge records',len(rag.df)); b.metric('Vector index','ChromaDB'); c.metric('Answer mode','Extractive RAG')
if page == 'Dataset':
    st.dataframe(rag.df, use_container_width=True)
elif page == 'Evaluation':
    st.write('Run 12 reference questions against the demonstration dataset.')
    if upload: st.warning('Evaluation requires the bundled dataset.')
    elif st.button('Run evaluation', disabled=not key):
        with st.spinner('Evaluating live responses...'):
            result = evaluate(rag,key,model,k,threshold)
        st.session_state.evaluation = result
    if not upload and 'evaluation' in st.session_state:
        result = st.session_state.evaluation
        st.metric('Exact expected answer match', f"{(result.status == 'PASS').mean():.0%}")
        st.dataframe(result,use_container_width=True)
        st.download_button('Download test report',result.to_csv(index=False),'test_report.csv','text/csv')
else:
    st.session_state.setdefault('messages',[])
    def show(m):
        with st.chat_message(m['role']):
            st.write(m['text'])
            if 'sources' in m:
                with st.expander('Retrieved evidence and cosine similarity'):
                    for r in m['sources']:
                        st.write(f"Record {r['id']} · similarity {r['score']:.3f}" + (' · cited' if r['id'] in m['ids'] else ''))
                        st.write(r['question']); st.write(r['answer'])
    for m in st.session_state.messages: show(m)
    if not key: st.warning('Enter your Groq API key in the sidebar to start.')
    question = st.chat_input('Ask about admissions, library, placements...', disabled=not key)
    if question:
        m = dict(role='user',text=question); st.session_state.messages.append(m); show(m)
        try:
            with st.spinner('Retrieving evidence and generating grounded response...'):
                answer,sources,ids = rag.ask(question,key,model,k,threshold)
            m = dict(role='assistant',text=answer,sources=sources,ids=ids)
            st.session_state.messages.append(m); show(m)
        except Exception as e:
            st.error(f'Request failed ({type(e).__name__}). Check API key, model availability and network.')
