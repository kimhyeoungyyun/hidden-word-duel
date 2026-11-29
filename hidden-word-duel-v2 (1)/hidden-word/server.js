'use strict';
const http=require('node:http'), fs=require('node:fs'), path=require('node:path'), crypto=require('node:crypto');
const WORDS='사과 바나나 연필 우산 바다 고양이 강아지 도서관 기차 자동차 학교 공원 달 별 구름 무지개 눈사람 모자 신발 가방 시계 거울 사진 카메라 컴퓨터 전화기 의자 책상 침대 냉장고 피아노 기타 축구 농구 테니스 수영 영화 음악 그림 소설 편지 지도 여행 비행기 공항 지하철 버스 자전거 산책 바람 햇살 벚꽃 장미 해바라기 나비 벌 코끼리 기린 사자 호랑이 토끼 펭귄 돌고래 고래 거북이 고등어 오징어 문어 치즈 우유 초콜릿 아이스크림 빵 떡볶이 김밥 라면 피자 햄버거 파스타 샌드위치 수박 복숭아 딸기 포도 레몬 오렌지 감자 당근 토마토 양파 버섯 호박 숲 사막 섬 호수 폭포 계곡 동굴 화산 모래 파도 등대 항구 잠수함 로봇 우주선 행성 은하 망원경 나침반 열쇠 자물쇠 보물 상자 왕관 다이아몬드 진주 동전 지갑 종이 가위 풀 붓 물감 퍼즐 체스 주사위 카드 풍선 촛불 케이크 선물 축제 콘서트 공연 무대 관객 배우 감독 기자 작가 의사 선생님 경찰 소방관 요리사 화가 건축가 정원 꽃병 화분 선인장 대나무 단풍 낙엽 눈꽃 겨울 여름 봄 가을 자석 전구 배터리 안경 이어폰 헤드폰 모니터 키보드 마우스 냄비 프라이팬 접시 숟가락 젓가락 텀블러 수건 비누 샴푸 칫솔 책갈피 일기장 달력 노트 스티커 목걸이 반지 팔찌 운동화 양말 장갑 목도리 코트 텐트 캠핑 모닥불 사다리 다리 터널 성벽 박물관 미술관 시장 백화점 카페 식당 병원 수족관 동물원 경기장 놀이공원'.split(' ');
const MAX_HINTS=10, MAX_ROUNDS=4, TTL=6*3600_000;
const err=(message,status=400)=>Object.assign(new Error(message),{status});
const clean=(v,max=30)=>typeof v==='string'?v.normalize('NFKC').trim().replace(/\s+/g,' ' ).slice(0,max):'';
const norm=v=>clean(v).replace(/\s/g,'').toLowerCase();
const word=v=>{let s=clean(v);if(!s||!/[\p{L}\p{N}]/u.test(s))throw err('단어를 입력해 주세요.');return s};
const randomWord=()=>WORDS[crypto.randomInt(WORDS.length)];
function draw(n){const set=new Set();while(set.size<n)set.add(randomWord());return [...set]}
const token=()=>crypto.randomBytes(24).toString('hex');
const send=(res,status,data)=>{res.writeHead(status,{'Content-Type':'application/json; charset=utf-8','Cache-Control':'no-store','X-Content-Type-Options':'nosniff'});res.end(JSON.stringify(data));};
async function body(req){let str='';for await(const chunk of req){str+=chunk;if(str.length>8192)throw err('입력이 너무 길어요.',413)}try{return JSON.parse(str||'{}')}catch{throw err('잘못된 요청입니다.')}}
function cosine(a,b){if(!Array.isArray(a)||!Array.isArray(b)||a.length!==b.length||!a.length)throw err('AI 응답 형식 오류',502);let dot=0,x=0,y=0;for(let i=0;i<a.length;i++){dot+=a[i]*b[i];x+=a[i]**2;y+=b[i]**2}const v=dot/Math.sqrt(x*y);if(!Number.isFinite(v))throw err('AI 벡터 계산 오류',502);return Math.round(Math.max(0,Math.min(99.9,v*100))*10)/10}
// Free Korean model: kekeappa/kor-static-embedding-128 (Apache-2.0).
// Only model files are downloaded from Hugging Face. All player text stays on this server.
const MODEL_URL='https://huggingface.co/kekeappa/kor-static-embedding-128/resolve/8e3db42/';
const EXTRA_WORDS='과일 채소 음식 음료 과수원 농장 열매 과즙 과자 디저트 간식 식사 식탁 주방 요리 조리 재료 설탕 소금 밀가루 반죽 국수 국물 고기 생선 해산물 바닷물 해변 모래사장 해수욕장 물고기 바닷속 바닷가 수면 물 물방울 비 빗물 장마 태풍 날씨 기상 하늘 햇빛 태양 일출 일몰 노을 별빛 우주 천체 위성 지구 천문학 행운 소원 기억 추억 시간 과거 현재 미래 역사 전통 문화 예술 미술 음악가 가수 악기 건반 현악기 연주 노래 음반 앨범 영화관 극장 드라마 연극 작품 그림자 실루엣 윤곽 반사 거울상 빛 어둠 밤 낮 학생 교실 교사 선생님 교수 학원 학습 공부 수업 강의 교육 교육기관 교과서 교재 교실 운동장 교정 캠퍼스 대학 초등학교 중학교 고등학교 시험 숙제 지식 도서 책 서적 독서 서점 사전 글자 문자 문장 언어 필기 펜 지우개 공책 필통 문구 문방구 문구점 종이 편지 우편 우체국 택배 상자 가방 배낭 손가방 옷 의류 패션 장식 액세서리 보석 장신구 귀걸이 신발 구두 운동 스포츠 경기 선수 공 라켓 코트 네트 경기장 체육관 운동선수 팀 우승 결승 메달 트로피 달리기 체조 체력 도로 차량 운전 교통 교통수단 정류장 역 철도 열차 전철 객차 승객 항공 여객기 비행 조종사 여행객 관광 관광지 숙소 호텔 지도 방향 위치 길 거리 산 등산 산맥 봉우리 정상 언덕 평야 초원 사막 모래 언덕 바위 돌 나무 수목 식물 꽃 풀 잎 가지 줄기 뿌리 씨앗 화초 정원 꽃집 화단 수목원 자연 풍경 경치 공기 숲속 산림 나무숲 동물 반려동물 애완동물 야생동물 포유류 조류 곤충 파충류 양서류 새 참새 독수리 병아리 강아지 개 고양이 애완견 고양잇과 사자 맹수 물개 바다사자 상어 물고기 고래 새끼 고래류 토끼 산토끼 호랑이 고슴도치 동물병원 수의사 집 주택 건물 건축 건축물 아파트 방 거실 침실 욕실 부엌 가구 소파 책장 식탁 장롱 서랍 전자제품 기계 기기 도구 전기 전자 디지털 휴대폰 스마트폰 휴대전화 통화 연락 메시지 화면 디스플레이 렌즈 촬영 사진기 사진가 사진첩 컴퓨터 노트북 피시 정보 인터넷 웹사이트 게임 놀이 장난감 보드게임 카드게임 퍼즐 수수께끼 추리 문제 정답 비밀 암호 열쇠 잠금 문 출입문 창문 유리 손잡이 금속 쇠 철 금 은 동 금화 은화 돈 화폐 은행 지폐 금융 지갑 돈가방 선물 포장 리본 축하 생일 기념일 파티 행사 축제 휴일 휴가 캠핑장 야영 야영지 텐트 불 불꽃 모닥불 연기 화재 소방서 소방차 병원 의료기관 진료 의학 의사 환자 치료 간호사 약국 약사 경찰서 경찰관 공무원 직업 일 직장 회사 사무실 직원 사무용품 상점 매장 가게 쇼핑 마트 슈퍼마켓 시장 백화점 카페 커피 찻집 식당 음식점 레스토랑 요리사 제빵사 빵집 베이커리 빵 과일주스 주스 생과일 사과나무 사과즙 사과주스 풋사과 청사과 사과파이 바나나우유 바나나빵 딸기우유 딸기잼 포도주스 레몬즙 레모네이드 우유 유제품 치즈 요거트 요구르트 빙수 아이스 바다표범 북극 남극 빙하 얼음 눈 눈송이 겨울옷 여름휴가 봄꽃 가을철 계절 단풍나무 낙엽 나뭇잎 장미꽃 벚나무 벚꽃나무 해바라기꽃 악보 기타리스트 피아니스트 피아노연주 건전지 충전기 전등 조명 등불 램프 안경테 선글라스 헤드셋 이어버드 스피커 음향 마이크 수건 타월 비누 거품 거품비누 세안 세제 치약 칫솔질 주전자 컵 물컵 머그컵 보온병 접시 그릇 사발 도자기 식기 냄비 솥 프라이팬 후라이팬 국자 젓가락질 숟갈 식기류'.split(' ');
let modelPromise=null, modelReady=false;
function parseWeights(bytes){
 const b=Buffer.from(bytes);if(b.length<16)throw Error('Invalid safetensors');
 const len=Number(b.readBigUInt64LE(0));if(!Number.isSafeInteger(len)||len<2||len>1000000||8+len>b.length)throw Error('Invalid header');
 const header=JSON.parse(b.subarray(8,8+len).toString('utf8'));
 const entry=Object.values(header).find(v=>v&&v.dtype==='F32'&&Array.isArray(v.shape)&&v.shape.length===2&&v.shape[1]===128);
 if(!entry)throw Error('Embedding matrix missing');
 const [rows,dim]=entry.shape,[first,last]=entry.data_offsets,base=8+len;
 if(!Number.isSafeInteger(rows)||rows<1||!Number.isSafeInteger(first)||first<0||last-first!==rows*dim*4||base+last>b.length)throw Error('Invalid embedding matrix');
 const matrix=new Float32Array(rows*dim);for(let i=0;i<matrix.length;i++)matrix[i]=b.readFloatLE(base+first+i*4);
 return {matrix,rows,dim};
}
async function loadModel(){
 if(!modelPromise)modelPromise=(async()=>{
  const {Tokenizer}=await import('@huggingface/tokenizers');
  const get=async(file)=>{const r=await fetch(MODEL_URL+file,{signal:AbortSignal.timeout(60000)});if(!r.ok)throw Error('Model download '+r.status);return r};
  const [config,weights]=await Promise.all([get('tokenizer.json').then(r=>r.json()),get('model.safetensors').then(r=>r.arrayBuffer())]);
  const tokenizer=new Tokenizer(config,{}), {matrix,rows,dim}=parseWeights(weights);
  const special=new Set((config.added_tokens||[]).filter(t=>t.special).map(t=>t.id));
  const vocab=config.model?.vocab||{};if(typeof vocab==='object'&&!Array.isArray(vocab)&&config.model.unk_token in vocab)special.add(vocab[config.model.unk_token]);
  const cache=new Map();
  function vector(text){const k=norm(text);if(cache.has(k))return cache.get(k);const ids=tokenizer.encode(text,{add_special_tokens:false}).ids.filter(id=>Number.isInteger(id)&&id>=0&&id<rows&&!special.has(id));if(!ids.length)return null;const v=new Float32Array(dim);for(const id of ids)for(let j=0;j<dim;j++)v[j]+=matrix[id*dim+j];let n=0;for(const x of v)n+=x*x;if(!n||!Number.isFinite(n))return null;n=Math.sqrt(n);for(let j=0;j<dim;j++)v[j]/=n;if(cache.size>=4096)cache.delete(cache.keys().next().value);cache.set(k,v);return v}
  // A curated pool supplies the extra clue, not an exhaustive Korean dictionary.
  const pool=[...new Set([...WORDS,...EXTRA_WORDS])];
  if(!vector('학교')||!vector('학생'))throw Error('Korean tokenizer validation failed');
  modelReady=true;console.log('FREE Korean AI ready');return {vector,pool};
 })().catch(e=>{modelPromise=null;modelReady=false;console.error('Free AI load:',e.message);throw err('무료 AI 모델을 불러오지 못했어요. 잠시 후 다시 시도해 주세요.',503)});
 return modelPromise;
}
function rawSimilarity(a,b){let dot=0;for(let j=0;j<a.length;j++)dot+=a[j]*b[j];return Math.max(-1,Math.min(1,dot))}
// Game-specific scaling: raw cosine .75 -> 95, unrelated <= 0 -> 0.
// Exact answers are separately compared; different words never score 100.
function gameScore(raw){const s=raw<=0?0:raw<=.75?raw/.75*95:95+(raw-.75)/.25*4.9;return Math.round(Math.max(0,Math.min(99.9,s))*10)/10}
async function aiSimilarity(a,b){const m=await loadModel(), va=m.vector(a),vb=m.vector(b);if(!va||!vb)throw err('AI가 인식할 수 있는 다른 단어를 입력해 주세요.');return gameScore(rawSimilarity(va,vb))}
async function aiReveal(secret,used){const m=await loadModel(),v=m.vector(secret);if(!v)throw err('AI가 인식할 수 없는 제시어예요.');const blocked=new Set([secret,...used].map(norm));let best=null,bestScore=-Infinity;for(const w of m.pool){if(blocked.has(norm(w)))continue;const x=m.vector(w);if(!x)continue;const score=rawSimilarity(v,x);if(score>bestScore){best=w;bestScore=score}}if(!best)throw err('추가 힌트를 찾지 못했어요.',502);return best}
function createServer({similarity=aiSimilarity,reveal=aiReveal}={}){
 const rooms=new Map(), rates=new Map();
 function get(code){let r=rooms.get(code);if(!r||Date.now()-r.touched>TTL)throw err('방이 없거나 만료되었어요.',404);return r}
 function auth(r,t){let i=r.players.findIndex(p=>p.token===t);if(i<0)throw err('입장 정보가 유효하지 않아요.',401);return i}
 function fresh(r){r.secret=null;r.hints=[];r.guesses=[];r.result=null;r.stage=1;r.phase='choose';r.host=(r.round-1)%2;r.candidate=r.mode==='random'?randomWord():null;}
 function finish(r,correct,points){const winner=correct?1-r.host:r.host;r.phase='result';r.result={winner,correct,secret:r.secret,points};}
 function view(r,i){return {code:r.code,me:i,round:r.round,maxRounds:MAX_ROUNDS,maxHints:MAX_HINTS,stage:r.stage||1,multiplier:r.round>=3?2:1,mode:r.mode,host:r.host,phase:r.phase,players:r.players.map(({name,score})=>({name,score})),secret:i===r.host||r.phase==='result'?r.secret:null,candidate:i===r.host?r.candidate:null,choices:i===r.host&&r.phase==='choose'&&r.mode==='original'?r.players[i].choices:[],hints:r.hints,guesses:r.guesses,result:r.result,busy:r.busy||false,aiConfigured:true};}
 function rate(req,kind){const k=(req.socket.remoteAddress||'local')+kind;let now=Date.now(),a=rates.get(k)||{count:0,until:now+60000};if(now>a.until)a={count:0,until:now+60000};if(++a.count>40)throw err('요청이 너무 많아요. 잠시 후 다시 시도해 주세요.',429);rates.set(k,a)}
 const timer=setInterval(()=>{let now=Date.now();for(const [c,r] of rooms)if(now-r.touched>TTL)rooms.delete(c);for(const [k,v] of rates)if(now>v.until)rates.delete(k)},60000);timer.unref();
 const server=http.createServer(async(req,res)=>{try{
 const u=new URL(req.url,'http://localhost');
 if(u.pathname==='/health'){return send(res,200,{ok:true,aiModel:'kor-static-embedding-128',aiReady:modelReady})}
 if(!u.pathname.startsWith('/api/')){if(req.method!=='GET')return send(res,405,{error:'허용되지 않는 요청'});const file={'/':'index.html','/app.js':'app.js','/style.css':'style.css'}[u.pathname];if(!file)return send(res,404,{error:'페이지 없음'});const content={'index.html':'text/html; charset=utf-8','app.js':'application/javascript; charset=utf-8','style.css':'text/css; charset=utf-8'}[file];res.writeHead(200,{'Content-Type':content,'Cache-Control':'no-store','X-Content-Type-Options':'nosniff','Referrer-Policy':'no-referrer','Content-Security-Policy':"default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self'; connect-src 'self'; img-src 'self' data:; base-uri 'none'; frame-ancestors 'none'"});return res.end(fs.readFileSync(path.join(__dirname,'public',file)))}
 if(req.method==='POST'&&!String(req.headers['content-type']||'').startsWith('application/json'))throw err('JSON 요청만 허용됩니다.',415);
 const action=u.pathname.slice(5),b=req.method==='POST'?await body(req):{};
 if(action==='create'&&req.method==='POST'){rate(req,'create');if(rooms.size>=500)throw err('방이 가득 찼어요.',503);let code;do{code=crypto.randomBytes(5).toString('hex').toUpperCase()}while(rooms.has(code));const p={name:clean(b.name,16)||'플레이어 1',token:token(),score:0,choices:draw(5)};let r={code,mode:['original','random','free'].includes(b.mode)?b.mode:'original',stage:1,players:[p],round:1,host:0,phase:'waiting',secret:null,candidate:null,hints:[],guesses:[],result:null,touched:Date.now()};rooms.set(code,r);return send(res,200,{token:p.token,state:view(r,0)})}
 if(action==='join'&&req.method==='POST'){rate(req,'join');const r=get(clean(b.code).toUpperCase());if(r.players.length>=2)throw err('이미 두 명이 입장했어요.',409);const p={name:clean(b.name,16)||'플레이어 2',token:token(),score:0,choices:draw(5)};r.players.push(p);fresh(r);r.touched=Date.now();return send(res,200,{token:p.token,state:view(r,1)})}
 const r=get(clean(u.searchParams.get('code')||b.code).toUpperCase());const i=auth(r,(req.headers.authorization||'').replace(/^Bearer /,''));r.touched=Date.now();
 if(action==='state'&&req.method==='GET')return send(res,200,view(r,i));
 if(req.method!=='POST')throw err('허용되지 않는 요청',405);
 if(r.busy)throw err('AI가 유사도를 계산하는 중이에요.',409);
 const isHost=i===r.host, phase=r.phase;
 if(action==='start'&&isHost&&phase==='choose'){
  const w=word(r.mode==='random'?r.candidate:b.word);if(r.mode==='original'){const index=r.players[i].choices.indexOf(w);if(index<0)throw err('봉투 속 단어를 선택하세요.');r.players[i].choices.splice(index,1)}if(similarity===aiSimilarity&&r.mode==='free'){r.busy=true;try{const m=await loadModel();if(!m.vector(w))throw err('AI가 인식할 수 있는 다른 제시어를 선택해 주세요.');}finally{r.busy=false}}r.secret=w;r.candidate=null;r.phase='hint';
 }
 else if(action==='hint'&&isHost&&phase==='hint'){
  const w=word(b.word);if(norm(w)===norm(r.secret))throw err('정답 자체를 힌트로 낼 수 없어요.');if(r.hints.some(h=>norm(h.word)===norm(w)))throw err('이미 공개한 힌트예요.');
  r.busy=true;try{const score=await similarity(r.secret,w);if(!Number.isFinite(score)||score<0||score>100)throw err('AI 점수 오류',502);const count=r.hints.filter(h=>h.stage===r.stage&&!h.auto).length+1;let extra=null;if(score<95&&count===MAX_HINTS){const used=[...r.hints.map(h=>h.word),w];const autoWord=await reveal(r.secret,used);if([r.secret,...used].some(x=>norm(x)===norm(autoWord)))throw err('AI 추가 힌트 오류',502);const extraScore=await similarity(r.secret,autoWord);if(!Number.isFinite(extraScore)||extraScore<0||extraScore>100)throw err('AI 점수 오류',502);extra={word:autoWord,score:extraScore,stage:r.stage,auto:true};}r.hints.push({word:w,score,stage:r.stage});if(extra)r.hints.push(extra);if(score>=95||count>=MAX_HINTS)r.phase='guess';}finally{r.busy=false;}
 }
 else if(action==='guess'&&!isHost&&phase==='guess'){
  const w=word(b.word);const correct=norm(w)===norm(r.secret),mult=r.round>=3?2:1,points=correct?mult:r.stage*mult;r.guesses.push({word:w,correct,stage:r.stage,points});r.players[correct?i:r.host].score+=points;if(correct||r.stage===3)finish(r,correct,points);else{r.stage++;r.phase='hint'}
 }
 else if(action==='next'&&phase==='result'&&isHost){if(r.round>=MAX_ROUNDS){r.round=1;r.players.forEach(p=>{p.score=0;p.choices=draw(5)})}else r.round++;fresh(r)}
 else throw err('현재는 해당 행동을 할 수 없어요.',409);
 return send(res,200,view(r,i));
 }catch(e){return send(res,e.status||500,{error:e.status?e.message:'서버 처리 중 오류가 발생했어요. 다시 시도해 주세요.'})}});
 server.on('close',()=>clearInterval(timer));return server;
}
if(require.main===module){const port=Number(process.env.PORT)||3000;createServer().listen(port,'0.0.0.0',()=>{console.log('HIDDEN WORD: http://localhost:'+port);loadModel().catch(()=>{});});}
module.exports={createServer,cosine,parseWeights,gameScore,rawSimilarity};
