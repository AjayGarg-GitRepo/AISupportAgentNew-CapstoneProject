"""One-off approved synthetic DOCX ingestion. Dry-run unless --apply is provided."""
import os,re,argparse
from pathlib import Path
from docx import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document as LCDocument

def parse_docx(path):
 sections=[];current=None
 for paragraph in Document(str(path)).paragraphs:
  text=paragraph.text.strip()
  if not text:continue
  if text.lower().startswith('suggested synthetic test questions'):break
  match=re.match(r'^(KB-\d+)\s*\|\s*(.+)$',text)
  if match:
   if current and current['text'].strip():sections.append(current)
   current={'source_id':match.group(1),'title':match.group(2),'text':''}
  elif current:current['text']+=text+'\n'
 if current and current['text'].strip():sections.append(current)
 if not sections:raise ValueError('No KB-### | Title headings found; inspect document and adapt parser before ingestion')
 if len({s['source_id'] for s in sections})!=len(sections):raise ValueError('Duplicate source IDs')
 return sections

def main():
 p=argparse.ArgumentParser();p.add_argument('--file',required=True);p.add_argument('--apply',action='store_true');args=p.parse_args()
 path=Path(args.file);sections=parse_docx(path)
 if 'KB-008' not in {s['source_id'] for s in sections}:raise ValueError('KB-008 not found in parsed document; refusing upsert')
 splitter=RecursiveCharacterTextSplitter(chunk_size=350,chunk_overlap=50)
 docs=[];ids=[];tenant=os.getenv('PINECONE_TENANT','demo-tenant')
 for s in sections:
  for i,text in enumerate(splitter.split_text(s['text'])):
   docs.append(LCDocument(page_content=text,metadata={'source_id':s['source_id'],'title':s['title'],'tenant':tenant,'approved':True,'document_name':path.name,'chunk_index':i}))
   ids.append(f"synthetic-final-{s['source_id']}-{i}")
 print('Mode:', 'UPSERT' if args.apply else 'DRY_RUN','Sources:',[s['source_id'] for s in sections],'Chunks:',len(docs))
 if not args.apply:return
 from pinecone import Pinecone
 from langchain_google_genai import GoogleGenerativeAIEmbeddings
 from langchain_pinecone import PineconeVectorStore
 pc=Pinecone(api_key=os.environ['PINECONE_API_KEY']);name=os.getenv('PINECONE_INDEX_NAME','support-phase4-enhanced-demo')
 if not pc.has_index(name):raise RuntimeError('Pinecone index not found')
 index=pc.Index(name);dim=int(os.getenv('EMBED_DIM','768'))
 if index.describe_index_stats().get('dimension') not in (None,dim):raise RuntimeError('Embedding dimension mismatch')
 emb=GoogleGenerativeAIEmbeddings(model=os.getenv('EMBED_MODEL','gemini-embedding-2-preview'),output_dimensionality=dim)
 store=PineconeVectorStore(index=index,embedding=emb,namespace=os.getenv('PINECONE_NAMESPACE','tenant-demo-tenant'))
 store.add_documents(docs,ids=ids)
 print('Upsert complete. Existing KB-SAMPLE-001 vectors retained; rerun retrieval evaluation.')
if __name__=='__main__':main()
