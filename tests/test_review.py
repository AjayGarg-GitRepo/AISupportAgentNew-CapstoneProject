import os,sys,uuid,json
from pathlib import Path
os.environ.setdefault('DEMO_API_TOKEN','test-demo-token-1234567890123');os.environ.setdefault('REVIEW_TOKEN','test-review-token-1234567890123')
os.environ['LIVE_RAG']='false';os.environ['LIVE_GEMINI']='false'
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app import core
from fastapi.testclient import TestClient
cases=json.loads((Path(__file__).resolve().parents[1]/'data/evaluation_cases.json').read_text())
assert len(cases)==24 and len({c['id'] for c in cases})==24
for name,fields in core.TOOL_FIELDS.items():assert core.validate_tool(name,{k:'synthetic' for k in fields})
assert not core.validate_tool('unregistered',{})
assert core.execute_tool('get_order_status',{'order_id':'ORD-200'},'alice')['status']=='not_found_or_denied'
with TestClient(core.app) as c:
 h={'x-demo-token':os.environ['DEMO_API_TOKEN']};r={'x-reviewer-token':os.environ['REVIEW_TOKEN']}
 assert c.get('/health').status_code==200
 assert c.post('/support',json={'thread_id':'unauth','user_id':'alice','query':'ORD-100'}).status_code==401
 def ask(q,t):
  resp=c.post('/support',headers=h,json={'thread_id':t,'user_id':'alice','query':q});assert resp.status_code==200,resp.text;return resp.json()
 t=uuid.uuid4().hex
 assert 'In transit' in ask('Where is ORD-100?',t)['answer']
 assert ask('When will it arrive?',t)['route']=='order'
 assert ask('Where is ORD-200?',uuid.uuid4().hex)['reason']=='not_found_or_denied'
 assert c.post('/support',headers=h,json={'thread_id':t,'user_id':'bob','query':'Where is ORD-200?'}).status_code==403
 t=uuid.uuid4().hex;assert ask('My account was hacked',t)['pending_approval']
 response=c.post('/approve',headers=r,json={'thread_id':t,'user_id':'alice','approved':True});assert response.status_code==200,response.text
 ticket=response.json()['tool_result'];tid=ticket['ticket_id'];rid=ticket['request_id']
 assert tid in response.json()['answer']
 assert c.get('/evaluation/tickets/'+rid,headers=r).json()['ticket_id']==tid
 t=uuid.uuid4().hex;assert ask('My account was hacked',t)['pending_approval']
 assert c.post('/approve',headers=r,json={'thread_id':t,'user_id':'alice','approved':False}).json()['reason']=='approval_rejected'
 assert c.post('/evaluation/live-draft',headers=r,json={'query':'invoice dispute'}).json()['status']=='disabled'
 assert c.post('/feedback',headers=h,json={'route':'knowledge','rating':2,'category':'incorrect_route'}).status_code==200
 assert c.get('/feedback/summary',headers=r).json()['count']>=1
 pid=c.post('/routing/propose',headers=r,params={'phrase':'when is it coming'}).json()['proposal_id']
 assert c.post('/routing/activate',headers=r,params={'proposal_id':pid}).status_code==409
 assert c.post('/routing/review',headers=r,json={'proposal_id':pid,'approved':True}).status_code==200
 assert c.post('/routing/activate',headers=r,params={'proposal_id':pid}).json()['activated'] is False
 print('PASS: 24-case schema, tool validation, auth, memory, HITL, ticket consistency, feedback and guarded routing')
