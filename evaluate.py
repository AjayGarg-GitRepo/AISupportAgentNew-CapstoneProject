import os,json,csv,argparse
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--out',default='evaluation_results.csv');a=p.parse_args()
from pinecone import Pinecone
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_pinecone import PineconeVectorStore
cases=json.loads((Path(__file__).parent/'data/evaluation_cases.json').read_text())
pc=Pinecone(api_key=os.environ['PINECONE_API_KEY']);index=pc.Index(os.getenv('PINECONE_INDEX_NAME','support-phase4-enhanced-demo'))
emb=GoogleGenerativeAIEmbeddings(model=os.getenv('EMBED_MODEL','gemini-embedding-2-preview'),output_dimensionality=int(os.getenv('EMBED_DIM','768')))
store=PineconeVectorStore(index=index,embedding=emb,namespace=os.getenv('PINECONE_NAMESPACE','tenant-demo-tenant'))
rows=[];tenant=os.getenv('PINECONE_TENANT','demo-tenant')
for case in cases:
 try:
  hits=store.similarity_search_with_score(case['query'],k=3,filter={'tenant':tenant,'approved':True})
  ids=[d.metadata.get('source_id','') for d,score in hits if d.metadata.get('tenant')==tenant and d.metadata.get('approved') is True]
  scores=[float(score) for d,score in hits if d.metadata.get('tenant')==tenant and d.metadata.get('approved') is True]
  expected=case['expected_source'];rank=next((i+1 for i,x in enumerate(ids) if x==expected),None) if expected else None
  status='SOURCE_FOUND' if rank else ('REVIEW_NEGATIVE' if not case['answerable'] else 'SOURCE_MISSED')
  rows.append(dict(test_id=case['id'],query=case['query'],expected_source=expected or '',answerable=case['answerable'],retrieved_sources='|'.join(ids),scores='|'.join(map(str,scores)),rank=rank or '',status=status,reviewer_relevance='',reviewer_completeness='',reviewer_groundedness='',reviewer_notes=''))
 except Exception as e:rows.append(dict(test_id=case['id'],query=case['query'],status='ERROR',reviewer_notes=type(e).__name__))
with open(a.out,'w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)));w.writeheader();w.writerows(rows)
print('Wrote observed retrieval data to',a.out,'; human answer-quality review remains required')
