from pathlib import Path
import pandas as pd
from rag_engine import REFUSAL
ROOT = Path(__file__).parent

def evaluate(rag,key,model,k=4,threshold=0.30):
    cases = pd.read_csv(ROOT/'tests/cases.csv')
    results=[]
    for row in cases.itertuples():
        try:
            actual, sources, ids = rag.ask(row.question,key,model,k,threshold)
            grounded = (actual == REFUSAL and not ids) or (bool(ids) and actual == '\n\n'.join(r['answer'] for r in sources if r['id'] in ids))
            results.append(dict(question=row.question,expected=row.expected,actual=actual,grounded=grounded,status='PASS' if actual==row.expected and grounded else 'FAIL'))
        except Exception as e:
            results.append(dict(question=row.question,expected=row.expected,actual=type(e).__name__,grounded=False,status='ERROR'))
    return pd.DataFrame(results)

if __name__ == '__main__':
    import os
    from dotenv import load_dotenv
    from rag_engine import RAG,load_data
    load_dotenv()
    key=os.environ.get('GROQ_API_KEY')
    if not key: raise SystemExit('Set GROQ_API_KEY in .env first.')
    result=evaluate(RAG(load_data(ROOT/'data/university_faq.csv')),key,os.getenv('GROQ_MODEL','llama-3.3-70b-versatile'))
    result.to_csv(ROOT/'reports/test_report.csv',index=False)
    print(result.to_string(index=False))
