'use strict';
const http=require('node:http'), fs=require('node:fs'), path=require('node:path'), crypto=require('node:crypto');
const WORDS='사과 바나나 연필 우산 바다 고양이 강아지 도서관 기차 자동차 학교 공원 달 별 구름 무지개 눈사람 모자 신발 가방 시계 거울 사진 카메라 컴퓨터 전화기 의자 책상 침대 냉장고 피아노 기타 축구 농구 테니스 수영 영화 음악 그림 소설 편지 지도 여행 비행기 공항 지하철 버스 자전거 산책 바람 햇살 벚꽃 장미 해바라기 나비 벌 코끼리 기린 사자 호랑이 토끼 펭귄 돌고래 고래 거북이 고등어 오징어 문어 치즈 우유 초콜릿 아이스크림 빵 떡볶이 김밥 라면 피자 햄버거 파스타 샌드위치 수박 복숭아 딸기 포도 레몬 오렌지 감자 당근 토마토 양파 버섯 호박 숲 사막 섬 호수 폭포 계곡 동굴 화산 모래 파도 등대 항구 잠수함 로봇 우주선 행성 은하 망원경 나침반 열쇠 자물쇠 보물 상자 왕관 다이아몬드 진주 동전 지갑 종이 가위 풀 붓 물감 퍼즐 체스 주사위 카드 풍선 촛불 케이크 선물 축제 콘서트 공연 무대 관객 배우 감독 기자 작가 의사 선생님 경찰 소방관 요리사 화가 건축가 정원 꽃병 화분 선인장 대나무 단풍 낙엽 눈꽃 겨울 여름 봄 가을 자석 전구 배터리 안경 이어폰 헤드폰 모니터 키보드 마우스 냄비 프라이팬 접시 숟가락 젓가락 텀블러 수건 비누 샴푸 칫솔 책갈피 일기장 달력 노트 스티커 목걸이 반지 팔찌 운동화 양말 장갑 목도리 코트 텐트 캠핑 모닥불 사다리 다리 터널 성벽 박물관 미술관 시장 백화점 카페 식당 병원 수족관 동물원 경기장 놀이공원'.split(' ');
const MAX_HINTS=10, MAX_ROUNDS=4, TTL=6*3600_000;
const MATCHES={quick:{rounds:1,stages:1},duel:{rounds:2,stages:3},classic:{rounds:4,stages:3}};
const matchOf=v=>Object.hasOwn(MATCHES,v)?v:'classic';
const settings=r=>MATCHES[r.match];
const multiplier=r=>r.match==='classic'&&r.round>=3?2:1;
const err=(message,status=400)=>Object.assign(new Error(message),{status});
const clean=(v,max=30)=>typeof v==='string'?v.normalize('NFKC').trim().replace(/\s+/g,' ' ).slice(0,max):'';
const norm=v=>clean(v).replace(/\s/g,'').toLowerCase();
const word=v=>{let s=clean(v);if(!s||!/[\p{L}]/u.test(s)||!/^[\p{L}\p{N}]+(?: [\p{L}\p{N}]+)*$/u.test(s)||/[\u1100-\u11ff\u3130-\u318f\ua960-\ua97f\ud7b0-\ud7ff]/u.test(s))throw err('완성된 글자로 된 단어를 입력해 주세요.');return s};
const RECENT_LIMIT=100, WORD_TARGET=5500;
const DIFFICULTIES=['easy','normal','hard','mixed'];
const difficultyOf=v=>DIFFICULTIES.includes(v)?v:'normal';
function historyFrom(input){if(!Array.isArray(input))return [];const out=[];for(const x of input.slice(-RECENT_LIMIT)){if(typeof x!=='string'||x.length>30)continue;try{const k=norm(word(x));const i=out.indexOf(k);if(i!==-1)out.splice(i,1);out.push(k)}catch{}}return out.slice(-RECENT_LIMIT)}
function mergeHistory(...lists){return historyFrom(lists.flat());}
function draw(n,pool=WORDS,excluded=[]){const distinct=[...new Set(pool)];const blocked=new Set(excluded.map(norm));const available=distinct.filter(w=>!blocked.has(norm(w)));if(available.length<n)throw err('출제 가능한 단어가 부족해요. 다른 난이도를 선택해 주세요.',503);const out=[];while(out.length<n){const i=crypto.randomInt(available.length);out.push(available[i]);available[i]=available.at(-1);available.pop()}return out}
function pickPool(pools,difficulty,n,blocked){const chosen=pools[difficulty]||pools.normal;const nAvailable=chosen.filter(w=>!blocked.includes(norm(w))).length;return nAvailable>=n?chosen:pools.mixed}
function roomDraw(r,n,extra=[]){const blocked=[...new Set([...r.recent,...r.used,...extra].map(norm))];return draw(n,pickPool(r.pools,r.difficulty,n,blocked),blocked)}
const token=()=>crypto.randomBytes(24).toString('hex');
const send=(res,status,data)=>{res.writeHead(status,{'Content-Type':'application/json; charset=utf-8','Cache-Control':'no-store','X-Content-Type-Options':'nosniff'});res.end(JSON.stringify(data));};
async function body(req){let str='';for await(const chunk of req){str+=chunk;if(str.length>131072)throw err('입력이 너무 길어요.',413)}try{return JSON.parse(str||'{}')}catch{throw err('잘못된 요청입니다.')}}
function cosine(a,b){if(!Array.isArray(a)||!Array.isArray(b)||a.length!==b.length||!a.length)throw err('AI 응답 형식 오류',502);let dot=0,x=0,y=0;for(let i=0;i<a.length;i++){dot+=a[i]*b[i];x+=a[i]**2;y+=b[i]**2}const v=dot/Math.sqrt(x*y);if(!Number.isFinite(v))throw err('AI 벡터 계산 오류',502);return Math.round(Math.max(0,Math.min(99.9,v*100))*10)/10}
// Free Korean model: kekeappa/kor-static-embedding-128 (Apache-2.0).
// Only model files are downloaded from Hugging Face. All player text stays on this server.
const MODELS=[{name:'kor-static-embedding-128',dim:128,rev:'8e3db42'},{name:'kor-static-embedding-256',dim:256,rev:'main'}];
const EXTRA_WORDS='과일 채소 음식 음료 과수원 농장 열매 과즙 과자 디저트 간식 식사 식탁 주방 요리 조리 재료 설탕 소금 밀가루 반죽 국수 국물 고기 생선 해산물 바닷물 해변 모래사장 해수욕장 물고기 바닷속 바닷가 수면 물 물방울 비 빗물 장마 태풍 날씨 기상 하늘 햇빛 태양 일출 일몰 노을 별빛 우주 천체 위성 지구 천문학 행운 소원 기억 추억 시간 과거 현재 미래 역사 전통 문화 예술 미술 음악가 가수 악기 건반 현악기 연주 노래 음반 앨범 영화관 극장 드라마 연극 작품 그림자 실루엣 윤곽 반사 거울상 빛 어둠 밤 낮 학생 교실 교사 선생님 교수 학원 학습 공부 수업 강의 교육 교육기관 교과서 교재 교실 운동장 교정 캠퍼스 대학 초등학교 중학교 고등학교 시험 숙제 지식 도서 책 서적 독서 서점 사전 글자 문자 문장 언어 필기 펜 지우개 공책 필통 문구 문방구 문구점 종이 편지 우편 우체국 택배 상자 가방 배낭 손가방 옷 의류 패션 장식 액세서리 보석 장신구 귀걸이 신발 구두 운동 스포츠 경기 선수 공 라켓 코트 네트 경기장 체육관 운동선수 팀 우승 결승 메달 트로피 달리기 체조 체력 도로 차량 운전 교통 교통수단 정류장 역 철도 열차 전철 객차 승객 항공 여객기 비행 조종사 여행객 관광 관광지 숙소 호텔 지도 방향 위치 길 거리 산 등산 산맥 봉우리 정상 언덕 평야 초원 사막 모래 언덕 바위 돌 나무 수목 식물 꽃 풀 잎 가지 줄기 뿌리 씨앗 화초 정원 꽃집 화단 수목원 자연 풍경 경치 공기 숲속 산림 나무숲 동물 반려동물 애완동물 야생동물 포유류 조류 곤충 파충류 양서류 새 참새 독수리 병아리 강아지 개 고양이 애완견 고양잇과 사자 맹수 물개 바다사자 상어 물고기 고래 새끼 고래류 토끼 산토끼 호랑이 고슴도치 동물병원 수의사 집 주택 건물 건축 건축물 아파트 방 거실 침실 욕실 부엌 가구 소파 책장 식탁 장롱 서랍 전자제품 기계 기기 도구 전기 전자 디지털 휴대폰 스마트폰 휴대전화 통화 연락 메시지 화면 디스플레이 렌즈 촬영 사진기 사진가 사진첩 컴퓨터 노트북 피시 정보 인터넷 웹사이트 게임 놀이 장난감 보드게임 카드게임 퍼즐 수수께끼 추리 문제 정답 비밀 암호 열쇠 잠금 문 출입문 창문 유리 손잡이 금속 쇠 철 금 은 동 금화 은화 돈 화폐 은행 지폐 금융 지갑 돈가방 선물 포장 리본 축하 생일 기념일 파티 행사 축제 휴일 휴가 캠핑장 야영 야영지 텐트 불 불꽃 모닥불 연기 화재 소방서 소방차 병원 의료기관 진료 의학 의사 환자 치료 간호사 약국 약사 경찰서 경찰관 공무원 직업 일 직장 회사 사무실 직원 사무용품 상점 매장 가게 쇼핑 마트 슈퍼마켓 시장 백화점 카페 커피 찻집 식당 음식점 레스토랑 요리사 제빵사 빵집 베이커리 빵 과일주스 주스 생과일 사과나무 사과즙 사과주스 풋사과 청사과 사과파이 바나나우유 바나나빵 딸기우유 딸기잼 포도주스 레몬즙 레모네이드 우유 유제품 치즈 요거트 요구르트 빙수 아이스 바다표범 북극 남극 빙하 얼음 눈 눈송이 겨울옷 여름휴가 봄꽃 가을철 계절 단풍나무 낙엽 나뭇잎 장미꽃 벚나무 벚꽃나무 해바라기꽃 악보 기타리스트 피아니스트 피아노연주 건전지 충전기 전등 조명 등불 램프 안경테 선글라스 헤드셋 이어버드 스피커 음향 마이크 수건 타월 비누 거품 거품비누 세안 세제 치약 칫솔질 주전자 컵 물컵 머그컵 보온병 접시 그릇 사발 도자기 식기 냄비 솥 프라이팬 후라이팬 국자 젓가락질 숟갈 식기류'.split(' ');
// Curated Korean lexical relations complement the small free embedding model.
// These are game-score floors, not measured AI confidence.
const SYNONYMS=[
 '고기 육류','돼지고기 돈육','소고기 쇠고기 우육','닭고기 계육','기차 열차','비행기 항공기','자전거 사이클','스마트폰 휴대폰 휴대전화','컴퓨터 피시 PC','노트북 랩톱','카메라 사진기','반려동물 애완동물','책 서적','도서관 도서실','병원 의료기관','식당 음식점 레스토랑','카페 커피숍','우체국 우편국','의류 옷','배낭 백팩','바다 해양','숲 산림','태양 해','우주 코스모스','별 항성','시계 시간측정기','수건 타월','프라이팬 후라이팬','요구르트 요거트','숟가락 숟갈','계단 층계','사전 단어사전','지도 맵','축구 풋볼','농구 바스켓볼','배구 발리볼','자물쇠 잠금장치','화장실 변소','경찰관 경찰','소방관 소방대원','영화 무비','음악 뮤직','그림 회화 그림작품 드로잉','삽화 일러스트 일러스트레이션','스케치 소묘 밑그림','초상화 인물화','교사 선생님','학생 학도','목걸이 네크리스','반지 링'
].map(x=>x.split(' ').map(norm));
const TAXONOMY=[
 ['그림','삽화 일러스트 일러스트레이션 스케치 소묘 밑그림 인물화 초상화 풍경화 정물화 유화 수채화 수묵화 판화 만화 벽화 추상화 동양화 서양화 채색화 크로키'],
 ['미술','그림 회화 조각 판화 공예 디자인 드로잉 설치미술'],
 ['예술','미술 음악 문학 영화 무용 연극 사진 조각'],
 ['문학','소설 시 수필 희곡 동화'],
 ['학습','공부 수업 강의 복습 예습'],
 ['주거','집 주택 아파트 빌라 원룸'],
 ['조명','전등 전구 램프 등불 가로등'],
 ['식물','나무 꽃 풀 관목 선인장 대나무'],
 ['공연','콘서트 연극 뮤지컬 오페라 무용'],
 ['수납용품','상자 서랍 서랍장 가방 보관함'],
 ['고기','돼지고기 소고기 쇠고기 닭고기 오리고기 양고기 염소고기 목살 삼겹살 오겹살 갈비 등심 안심 채끝 사태 우둔살 항정살 갈매기살 앞다리살 뒷다리살 차돌박이 대패삼겹살 갈비살 양지 불고기 스테이크'],
 ['돼지고기','목살 삼겹살 오겹살 항정살 갈매기살 앞다리살 뒷다리살 대패삼겹살 돼지갈비 등갈비'],
 ['소고기','등심 안심 채끝 사태 우둔살 차돌박이 갈비살 양지 소갈비'],
 ['과일','사과 배 바나나 딸기 포도 복숭아 수박 참외 자두 체리 오렌지 귤 레몬 키위 망고 파인애플 감 멜론 블루베리'],
 ['채소','당근 감자 양파 배추 무 오이 상추 토마토 고추 브로콜리 양배추 시금치 호박 가지 파 마늘'],
 ['음식','고기 육류 생선 해산물 과일 채소 밥 국 빵 라면 떡볶이 김밥 피자 햄버거 파스타 샌드위치 스테이크 만두 김치 샐러드 치킨'],
 ['음료','물 우유 커피 차 주스 콜라 탄산수 녹차 홍차 레모네이드'],
 ['유제품','우유 치즈 요거트 요구르트 버터 크림'],
 ['디저트','케이크 아이스크림 초콜릿 푸딩 마카롱 쿠키 빙수'],
 ['동물','개 강아지 고양이 토끼 사자 호랑이 코끼리 기린 펭귄 고래 돌고래 거북이 나비 벌 말 소 돼지 양 닭 오리 곰 여우 늑대 원숭이'],
 ['반려동물','개 강아지 고양이 토끼 햄스터 앵무새'],
 ['새','참새 독수리 비둘기 까치 까마귀 펭귄 오리 닭 앵무새 부엉이'],
 ['곤충','나비 벌 개미 잠자리 모기 파리 무당벌레 메뚜기'],
 ['물고기','고등어 참치 연어 상어 붕어 잉어 광어 갈치 금붕어'],
 ['해산물','새우 게 조개 오징어 문어 낙지 굴 전복 해삼'],
 ['교통수단','자동차 버스 택시 기차 열차 지하철 전철 비행기 자전거 오토바이 배 선박 트럭'],
 ['자동차','승용차 택시 버스 트럭 경차 스포츠카 전기차'],
 ['운동','축구 농구 야구 배구 테니스 수영 달리기 등산 체조 배드민턴 탁구 골프'],
 ['악기','피아노 기타 바이올린 첼로 드럼 플루트 트럼펫 하모니카 가야금'],
 ['꽃','장미 벚꽃 해바라기 튤립 국화 백합 민들레 수선화 카네이션'],
 ['나무','소나무 대나무 단풍나무 벚나무 은행나무 참나무 사과나무'],
 ['가구','의자 책상 침대 소파 책장 식탁 장롱 서랍장 옷장'],
 ['전자제품','컴퓨터 스마트폰 노트북 모니터 키보드 마우스 냉장고 세탁기 텔레비전 이어폰 헤드폰 카메라 스피커'],
 ['문구','연필 지우개 볼펜 펜 공책 노트 필통 자 가위 색연필 샤프'],
 ['의류','옷 바지 셔츠 티셔츠 코트 재킷 점퍼 양말 장갑 목도리 모자 치마 원피스'],
 ['신발','운동화 구두 부츠 샌들 슬리퍼 등산화'],
 ['장신구','목걸이 반지 팔찌 귀걸이 브로치'],
 ['식기','접시 그릇 사발 숟가락 젓가락 컵 국자 포크 나이프'],
 ['조리도구','냄비 프라이팬 솥 칼 도마 국자 주걱'],
 ['천체','달 별 태양 행성 지구 위성 혜성 소행성'],
 ['행성','지구 수성 금성 화성 목성 토성 천왕성 해왕성'],
 ['계절','봄 여름 가을 겨울'],
 ['날씨','비 눈 바람 구름 안개 우박 태풍 장마 맑음 흐림'],
 ['직업','의사 간호사 교사 선생님 경찰관 소방관 요리사 화가 건축가 기자 작가 배우 감독 프로그래머'],
 ['건물','학교 병원 도서관 박물관 미술관 백화점 호텔 아파트 주택 식당 카페'],
 ['교육기관','학교 학원 대학교 대학 초등학교 중학교 고등학교 유치원'],
 ['보드게임','체스 바둑 장기 오목 윷놀이 카드게임'],
 ['보석','다이아몬드 진주 루비 사파이어 에메랄드'],
 ['색깔','빨강 파랑 노랑 초록 검정 하양 보라 분홍 주황 회색'],
 ['감정','기쁨 슬픔 분노 행복 두려움 사랑 놀라움'],
 ['가족','부모 어머니 아버지 형제 자매 할머니 할아버지 아들 딸'],
 ['수학','덧셈 뺄셈 곱셈 나눗셈 분수 기하학 대수 통계'],
 ['책','소설 만화 교과서 사전 잡지 동화 시집'],
 ['가방','배낭 백팩 손가방 여행가방 서류가방'],
 ['공간','방 거실 침실 부엌 욕실 교실 사무실'],
 ['자연','숲 바다 산 강 호수 계곡 폭포 사막 섬 초원'],
 ['주방용품','냄비 프라이팬 접시 그릇 숟가락 젓가락 컵 칼 도마'],
].map(([head,children])=>[norm(head),new Set(children.split(' ').map(norm))]);
const ASSOCIATIONS=[
 ['그림','물감 팔레트 색칠 붓 캔버스 화가 미술관 전시회 연필 색연필 이젤 색상 구도 명암 채색 작품 화폭 다빈치'],
 ['스케치','연필 종이 밑그림 구도 드로잉'],
 ['미술관','그림 회화 전시회 작품 작가 관람 전시실'],
 ['화가','그림 회화 붓 캔버스 물감 팔레트'],
 ['사진','이미지 그림 인화 앨범 렌즈 카메라'],
 ['소설','작가 문학 인물 이야기 줄거리 책 독서'],
 ['편지','우편 봉투 우표 메시지 손글씨 주소'],
 ['지도','지리 길 방향 위치 나침반 경로'],
 ['여행','관광 숙소 호텔 항공권 짐 여행가방'],
 ['의자','앉기 등받이 책상 방석 다리'],
 ['책상','의자 서랍 공부 사무실 책 컴퓨터'],
 ['침대','잠 이불 베개 매트리스 침실'],
 ['냉장고','냉동고 냉장 냉동 음식 보관 얼음'],
 ['거울','반사 얼굴 유리 거울상'],
 ['달','달빛 초승달 보름달 위성 밤'],
 ['별','별빛 밤하늘 은하 우주 별자리'],
 ['구름','하늘 비 안개 날씨 수증기'],
 ['무지개','색깔 비 햇빛 프리즘 일곱색'],
 ['바람','공기 풍속 태풍 선풍기 돌풍'],
 ['눈사람','눈 겨울 당근 추위'],
 ['자동차','운전 도로 바퀴 엔진 핸들 주차'],
 ['자전거','페달 바퀴 체인 핸들 자전거도로'],
 ['지하철','전철 역 승강장 노선 승객'],
 ['버스','정류장 운전기사 승객 노선'],
 ['공항','비행기 활주로 탑승권 출국 입국'],
 ['수영','수영장 물 수영복 자유형 배영'],
 ['농구','농구공 골대 드리블 슛 코트'],
 ['기타','줄 현악기 코드 연주 피크'],
 ['가방','짐 수납 지퍼 손잡이 어깨끈'],
 ['모자','머리 챙 야구모자 햇빛'],
 ['신발','발 신발끈 밑창 양말'],
 ['카메라','사진 촬영 렌즈 셔터 필름'],
 ['전화기','통화 전화 연락 휴대폰 수화기'],
 ['달력','날짜 요일 달 연도 일정'],
 ['일기장','일기 기록 하루 일상 기억'],
 ['사막','모래 낙타 오아시스 건조 사구'],
 ['섬','바다 해안 육지 배 무인도'],
 ['호수','물 저수지 연못 강 수면'],
 ['폭포','물 계곡 낙수 절벽'],
 ['동굴','암석 어둠 석회석 박쥐 지하'],
 ['화산','용암 마그마 분화 화산재 분화구'],
 ['등대','빛 배 항구 해안 항해'],
 ['잠수함','잠수 바닷속 선박 수중'],
 ['로봇','기계 인공지능 자동화 센서'],
 ['우주선','우주 로켓 우주비행사 발사'],
 ['망원경','관측 천체 렌즈 별 달'],
 ['나침반','방향 북쪽 지도 자석'],
 ['열쇠','자물쇠 문 잠금 열쇠구멍'],
 ['퍼즐','조각 맞추기 수수께끼 추리'],
 ['체스','체스판 킹 퀸 폰 보드게임'],
 ['주사위','숫자 확률 게임 던지기'],
 ['풍선','공기 헬륨 파티 고무'],
 ['촛불','양초 불꽃 빛 심지'],
 ['케이크','생일 촛불 크림 디저트'],
 ['콘서트','음악 공연 무대 관객 가수'],
 ['무대','공연 배우 관객 조명 커튼'],
 ['박물관','전시 유물 역사 관람'],
 ['동물원','동물 사육사 우리 관람'],
 ['수족관','물고기 수조 물 해양생물'],
 ['놀이공원','놀이기구 롤러코스터 회전목마 관람차'],
 ['시장','상인 가게 장보기 가격 물건'],
 ['백화점','쇼핑 매장 상품 엘리베이터'],
 ['운동장','학교 운동 달리기 경기장'],
 ['정원','식물 꽃 화단 나무 잔디'],
 ['모닥불','불 장작 캠핑 불꽃'],
 ['텐트','캠핑 야영 천막 침낭'],
 ['학교','학생 교실 교사 선생님 수업 학습 교과서 운동장 시험 숙제'],
 ['고기','정육점 육즙 구이 불판 바비큐 단백질 고깃집 정육 도축'],
 ['바다','파도 해변 모래사장 바닷물 물고기 해수욕장 등대 항구'],
 ['그림자','실루엣 빛 햇빛 윤곽 어둠 반사'],
 ['도서관','책 서적 독서 책장 사서 대출 열람실'],
 ['축구','공 골대 슛 선수 경기장 골키퍼'],
 ['테니스','라켓 코트 네트 공 서브 선수'],
 ['병원','의사 간호사 환자 진료 치료 의료 약국'],
 ['카페','커피 원두 음료 디저트 바리스타'],
 ['영화','배우 감독 극장 영화관 관객 스크린'],
 ['사진','카메라 렌즈 촬영 사진첩'],
 ['우산','비 장마 빗물 방수'],
 ['시계','시간 초 분 시 알람'],
 ['컴퓨터','키보드 마우스 모니터 인터넷 소프트웨어'],
 ['기차','철도 선로 역 승객 객차'],
 ['비행기','공항 활주로 조종사 승객 비행'],
 ['사과','사과나무 사과즙 사과주스 풋사과 청사과 과수원'],
 ['피아노','건반 연주 악보 피아니스트'],
 ['꽃','꽃잎 꽃병 꽃집 화단 향기'],
 ['겨울','눈 눈사람 얼음 추위 목도리'],
 ['여름','더위 바다 해수욕장 휴가 선풍기'],
 ['봄','벚꽃 새싹 개화'],['가을','단풍 낙엽 추수'],
 ['선물','포장 리본 생일 축하 기념일'],
 ['지갑','돈 동전 지폐 카드'],
 ['자물쇠','열쇠 잠금 문'],
].map(([head,children])=>[norm(head),new Set(children.split(' ').map(norm))]);
function variants(w){const k=norm(w), group=SYNONYMS.find(g=>g.includes(k));return group||[k]}
function lexicalFloor(a,b){
 const aa=variants(a),bb=variants(b);if(norm(a)===norm(b))return 100;
 if(aa.some(x=>bb.includes(x)))return 97;
 let score=0;
 for(const [head,children] of TAXONOMY){const ah=aa.includes(head),bh=bb.includes(head),ac=aa.some(x=>children.has(x)),bc=bb.some(x=>children.has(x));if((ah&&bc)||(bh&&ac))score=Math.max(score,90);else if(ac&&bc)score=Math.max(score,66)}
 for(const [head,children] of ASSOCIATIONS){if((aa.includes(head)&&bb.some(x=>children.has(x)))||(bb.includes(head)&&aa.some(x=>children.has(x))))score=Math.max(score,76)}
 return score;
}
const LEXICAL_POOL=[...new Set([...SYNONYMS.flat(),...TAXONOMY.flatMap(([h,c])=>[h,...c]),...ASSOCIATIONS.flatMap(([h,c])=>[h,...c])])];
// V5 word bank. Public lists are loaded as DATA only, never evaluated as JavaScript.
// Learner word/headword and POS data: https://github.com/julienshim/combined_korean_vocabulary_list
// Noun list (CC0): https://github.com/han-dle/pd-korean-noun-list-for-wordles
// Shiberu Korean Word Frequency List 2026 by Shiberu (https://shiberu.app/korean-frequency-list), licensed under CC BY 4.0.
const VOCAB_URL='https://raw.githubusercontent.com/julienshim/combined_korean_vocabulary_list/master/results.tsv';
const NOUN_URL='https://raw.githubusercontent.com/han-dle/pd-korean-noun-list-for-wordles/main/src/AllNouns.js';
const FREQ_URL='https://shiberu.app/data/frequency/ko-frequency-2026.tsv';
const SEED_EASY='사랑 행복 기쁨 슬픔 친구 가족 집 사람 음식 과일 채소 동물 나무 꽃 물 하늘 바람 산 강 길 시간 돈 책 노래 꿈 희망 비 눈 밤 아침 저녁 여름 겨울 봄 가을 바다 학교 운동 여행 사진 그림 고기 손 발 얼굴 머리 마음 구름 선물 약속 생일 하루 주말 휴일 이름 소리 빛 색 종이 우유 빵 밥 국 방 문 창문 신호 지도 거리 마을 도시 나라 지구 별 달 태양'.split(' ');
const SEED_NORMAL='기억 추억 평화 자유 운명 우정 믿음 용기 노력 정직 인내 감사 배려 소원 목표 선택 기회 감정 미소 눈물 행복감 호기심 상상력 창의력 재능 성격 습관 책임 규칙 질서 균형 변화 성장 도전 모험 경험 발견 발명 탐험 미래 과거 현재 역사 문화 전통 예절 지식 정보 생각 이야기 비밀 의문 질문 대답 정답 오류 문제 해결 원인 결과 이유 계획 전략 전술 집중 판단 추리 추측 관찰 직감 결정 경쟁 협력 응원 우승 패배 승리 실수 성공 실패 일상 휴식 여유 추억 신뢰 존중 관심 이해 공감 대화 관계 약속 만남 이별 여행지 정류장 지하도 지평선 수평선 그림자 노을 햇빛 새벽 저녁놀 달빛 별자리 은하수 자전거도로 전망대 등산로 모래사장 산책로 분수대 횡단보도 신호등 교차로 주차장 주유소 세차장 교통카드 휴게소 탑승권 여권 안내판 표지판 기념품 우편함 소포 엽서 봉투 도장 책상다리 서랍장 책꽂이 책장 책받침 연필깎이 수정테이프 형광펜 필기구 스케치북 물감통 붓통 팔레트 수채화 유화 풍경화 인물화 소묘 삽화 만화 캐릭터 도안 포스터 액자 전시회 전시관 공연장 객석 무대조명 배경음악 음향기기 녹음기 음표 멜로디 리듬 합창 합주 독주 악보집 음반집 연주회 가요 동요 민요 교향곡 도서 대출 반납 책표지 책등 목차 독서록 독후감 수필 시집 동화책 소설책 신문 잡지 만화책'.split(' ');
const SEED_HARD='관성 중력 마찰 압력 탄성 밀도 부력 파동 진동 공명 굴절 회절 반사 투과 분산 스펙트럼 전류 전압 저항 회로 반도체 전자기 유도 자성 극성 결정체 용해 용액 농도 산화 환원 촉매 원소 분자 원자 이온 동위원소 합금 섬유 고분자 효소 엽록소 광합성 생태계 생물군 유전자 세포조직 광물 암석 지층 지각 맨틀 침식 퇴적 단층 융기 지진파 해류 조류 기압 기단 전선 대기권 성층권 복사 열역학 열전도 대류 응결 증발 승화 일식 월식 공전 자전 궤도 소행성 혜성 성운 은하 블랙홀 적색거성 백색왜성 초신성 중성자별 망원경 분광기 관측소 가속도 각속도 회전축 좌표계 방정식 함수 정수 유리수 무리수 소수점 분수 수열 확률 통계 표본 모집단 상관관계 인과관계 귀납 연역 가설 검증 논증 모순 역설 비유 은유 직유 상징 서사 복선 반전 발단 절정 결말 서정 운율 문체 문맥 어휘 어원 품사 접사 관형어 부사어 주어 서술어 목적어 형태소 음절 자음 모음 동음이의어 유의어 반의어 어감 의미론 기호학 철학 윤리 미학 존재론 인식론 논리학 가치관 세계관 이념 개념 추상 구체 범주 본질 현상 관념 직관 의식 무의식 자아 정체성 자율성 회복력 연대감 소속감 공정성 다양성 상호성 지속성 일관성 효율성 합리성 독창성 복합성 불확실성 개연성 필연성 우연성 가능성 타당성 정당성 변별력 통찰력 설득력 분석력 분별력 인과율 패러다임 알고리즘 암호화 데이터베이스 인터페이스 네트워크 프로토콜 캐시 컴파일러 변수 배열 객체 상속 모듈 서버 클라이언트 센서 액추에이터 기어 베어링 스프링 캠 링크 프레임 하중 공차 치수 조립 구조물 철골 철근 콘크리트 기초 슬래브 보 기둥 단면도 평면도 입면도 설계도 도면 지형도 축척 투시도 원근법 대칭 균형 비례 구성 조형 조각 공예 판화 서예 민화 추상화 정물화 색채 채도 명도 색상 대비 질감 명암 구도 소실점'.split(' ');
// Avoid ambiguous particles, explicit/adult/violent vocabulary and rare strings in automatic draws.
const AUTO_BLOCK=/^(것|수|등|중|말|전|후|때|이|그|저|내|나|너|우리|한|두|세|네|여러|각|바|데|지|듯|뿐|만|대로|만큼|경우)$/;
const AUTO_SENSITIVE=/성인물|음란|포르노|성관계|성행위|성폭|성매매|자살|자해|마약|대마|필로폰|도박|총기|폭탄|수류탄|살인|살해|고문|절단|혐오|욕설|담배|흡연|^술$|소주|맥주|위스키|와인|주류/;
function usableWord(w){return typeof w==='string'&&/^[가-힣]{1,8}$/.test(w)&&!AUTO_BLOCK.test(w)&&!AUTO_SENSITIVE.test(w)}
function readLearnerTSV(text){const tiers=new Map();for(const line of String(text).split(/\r?\n/).slice(1)){let [rank,w,pos,,,level,topik]=line.split('\t');if(!w||!pos?.split('/').includes('명사'))continue;w=w.replace(/\d+$/,'');if(!usableWord(w))continue;const tier=level==='A'||topik==='초급'?1:level==='B'||topik==='중급'?2:3;tiers.set(w,Math.min(tier,tiers.get(w)||3));}return tiers}
function addFrequencyNouns(tiers,nounText,freqText){const nouns=new Set([...String(nounText).matchAll(/['"]([가-힣]{1,8})['"]/g)].map(m=>m[1]));if(nouns.size<5000)throw Error('noun list format');for(const line of String(freqText).split(/\r?\n/).slice(1)){const [rank,w]=line.split('\t');const r=Number(rank);if(!Number.isFinite(r)||r>22000||tiers.size>=WORD_TARGET)break;if(!usableWord(w)||w.length<2||!nouns.has(w)||tiers.has(w))continue;tiers.set(w,r<=2500?1:r<=9000?2:3)}return tiers}
function baseTiers(){const t=new Map();for(const w of [...WORDS,...SEED_EASY])if(usableWord(w))t.set(w,1);for(const w of SEED_NORMAL)if(usableWord(w)&&!t.has(w))t.set(w,2);for(const w of SEED_HARD)if(usableWord(w)&&!t.has(w))t.set(w,3);for(const w of LEXICAL_POOL)if(usableWord(w)&&!t.has(w))t.set(w,2);return t}
function makePools(tiers,recognized=()=>true){const pools={easy:[],normal:[],hard:[],mixed:[]};for(const [w,t] of tiers){if(!usableWord(w)||!recognized(w))continue;pools[['','easy','normal','hard'][t]||'normal'].push(w);pools.mixed.push(w)}return pools}
const fallbackPools=()=>makePools(baseTiers());
let wordPoolPromise=null,wordReport={status:'loading',total:0};
async function fetchWordData(url,max=8_000_000){const res=await fetch(url,{signal:AbortSignal.timeout(20000)});if(!res.ok)throw Error('HTTP '+res.status);const b=Buffer.from(await res.arrayBuffer());if(b.length>max)throw Error('word data too large');return b.toString('utf8')}
async function loadWordPools(){if(!wordPoolPromise)wordPoolPromise=(async()=>{const m=await loadModel(),tiers=baseTiers();let sources=['curated'];try{const src=readLearnerTSV(await fetchWordData(VOCAB_URL,1_000_000));if(src.size<3000)throw Error('learner data format');for(const [w,t] of src)if(!tiers.has(w))tiers.set(w,t);sources.push('learner nouns')}catch(e){console.warn('learner word source unavailable:',e.message)}try{const [n,f]=await Promise.all([fetchWordData(NOUN_URL),fetchWordData(FREQ_URL,3_000_000)]);addFrequencyNouns(tiers,n,f);sources.push('frequency-filtered nouns')}catch(e){console.warn('supplemental word source unavailable:',e.message)}const pools=makePools(tiers,w=>Boolean(m.recognizes?m.recognizes(w):m.vector(w)));if(pools.mixed.length<20)throw Error('Not enough AI-readable words');wordReport={status:'ready',sources,total:pools.mixed.length,easy:pools.easy.length,normal:pools.normal.length,hard:pools.hard.length};console.log('V5 WORD BANK '+JSON.stringify(wordReport));return pools})().catch(e=>{wordPoolPromise=null;wordReport={status:'error',total:0};throw err('AI 단어 목록을 준비하지 못했어요. 다시 시도해 주세요.',503)});return wordPoolPromise}
function combinedScore(a,b,raw){return Math.max(lexicalFloor(a,b),raw===null?0:gameScore(raw))}

let modelPromise=null, modelReady=false, modelReport=null;
function parseWeights(bytes,expectedDim=128){
 const b=Buffer.from(bytes);if(b.length<16)throw Error('Invalid safetensors');
 const len=Number(b.readBigUInt64LE(0));if(!Number.isSafeInteger(len)||len<2||len>1000000||8+len>b.length)throw Error('Invalid header');
 const header=JSON.parse(b.subarray(8,8+len).toString('utf8'));
 const entry=Object.values(header).find(v=>v&&v.dtype==='F32'&&Array.isArray(v.shape)&&v.shape.length===2&&v.shape[1]===expectedDim);
 if(!entry)throw Error('Embedding matrix missing');
 const [rows,dim]=entry.shape,[first,last]=entry.data_offsets,base=8+len;
 if(!Number.isSafeInteger(rows)||rows<1||!Number.isSafeInteger(first)||first<0||last-first!==rows*dim*4||base+last>b.length)throw Error('Invalid embedding matrix');
 const matrix=new Float32Array(rows*dim);for(let i=0;i<matrix.length;i++)matrix[i]=b.readFloatLE(base+first+i*4);
 return {matrix,rows,dim};
}
// A small human-authored validation set chooses the better model for this game.
// It is a smoke test, not a comprehensive accuracy benchmark.
const BENCHMARK=[['그림','삽화','자동차'],['그림','드로잉','냉장고'],['고기','삼겹살','지하철'],['학교','학생','파도'],['음악','악기','감자'],['바다','파도','키보드'],['사과','과일','시계'],['동물','고양이','연필'],['우산','비','피아노'],['기차','철도','장미'],['의자','가구','별'],['자전거','페달','우유'],['병원','환자','나무'],['커피','원두','목걸이'],['도서관','책','호랑이'],['카메라','렌즈','떡볶이']];
function evaluateModel(model){let passed=0,margin=0;for(const [a,b,c] of BENCHMARK){const x=model.vector(a),y=model.vector(b),z=model.vector(c);if(!x||!y||!z)continue;const d=rawSimilarity(x,y)-rawSimilarity(x,z);if(d>0)passed++;margin+=d;}return {passed,total:BENCHMARK.length,margin:Math.round(margin*1000)/1000}}
async function openModel(spec){
  const {Tokenizer}=await import('@huggingface/tokenizers');
  const get=async(file)=>{const r=await fetch(`https://huggingface.co/kekeappa/${spec.name}/resolve/${spec.rev}/${file}`,{signal:AbortSignal.timeout(45000)});if(!r.ok)throw Error('Model download '+r.status);return r};
  const [config,weights]=await Promise.all([get('tokenizer.json').then(r=>r.json()),get('model.safetensors').then(r=>r.arrayBuffer())]);
  const tokenizer=new Tokenizer(config,{}), {matrix,rows,dim}=parseWeights(weights,spec.dim);
  const special=new Set((config.added_tokens||[]).filter(t=>t.special).map(t=>t.id));
  const vocab=config.model?.vocab||{};if(typeof vocab==='object'&&!Array.isArray(vocab)&&config.model.unk_token in vocab)special.add(vocab[config.model.unk_token]);
  const cache=new Map();
  function vector(text){const k=norm(text);if(cache.has(k))return cache.get(k);const ids=tokenizer.encode(text,{add_special_tokens:false}).ids.filter(id=>Number.isInteger(id)&&id>=0&&id<rows&&!special.has(id));if(!ids.length)return null;const v=new Float32Array(dim);for(const id of ids)for(let j=0;j<dim;j++)v[j]+=matrix[id*dim+j];let n=0;for(const x of v)n+=x*x;if(!n||!Number.isFinite(n))return null;n=Math.sqrt(n);for(let j=0;j<dim;j++)v[j]/=n;if(cache.size>=4096)cache.delete(cache.keys().next().value);cache.set(k,v);return v}
  if(!vector('학교')||!vector('학생'))throw Error('Korean tokenizer validation failed');
  function recognizes(text){const ids=tokenizer.encode(text,{add_special_tokens:false}).ids;return ids.length>0&&ids.every(id=>Number.isInteger(id)&&id>=0&&id<rows&&!special.has(id))&&Boolean(vector(text));}
  return {vector,recognizes,name:spec.name};
}
async function loadModel(){
 if(!modelPromise)modelPromise=(async()=>{
  const candidates=[];for(const spec of MODELS){try{const m=await openModel(spec);candidates.push({...m,check:evaluateModel(m)});}catch(e){console.warn(spec.name+' unavailable: '+e.message)}}
  if(!candidates.length)throw Error('No model available');
  candidates.sort((a,b)=>b.check.passed-a.check.passed||b.check.margin-a.check.margin);
  const best=candidates[0];modelReport={selected:best.name,candidates:candidates.map(({name,check})=>({name,...check}))};
  modelReady=true;console.log('FREE Korean AI V5 ready '+JSON.stringify(modelReport));
  return {vector:best.vector,recognizes:best.recognizes,pool:[...new Set([...WORDS,...EXTRA_WORDS,...LEXICAL_POOL])],name:best.name};
 })().catch(e=>{modelPromise=null;modelReady=false;console.error('Free AI load:',e.message);throw err('무료 AI 모델을 불러오지 못했어요. 잠시 후 다시 시도해 주세요.',503)});
 return modelPromise;
}
function rawSimilarity(a,b){let dot=0;for(let j=0;j<a.length;j++)dot+=a[j]*b[j];return Math.max(-1,Math.min(1,dot))}
// Game-specific scaling: raw cosine .75 -> 95, unrelated <= 0 -> 0.
// Exact answers are separately compared; different words never score 100.
function gameScore(raw){const s=raw<=0?0:raw<=.75?raw/.75*95:95+(raw-.75)/.25*4.9;return Math.round(Math.max(0,Math.min(99.9,s))*10)/10}
async function aiSimilarity(a,b){const m=await loadModel(), va=m.vector(a),vb=m.vector(b);const floor=lexicalFloor(a,b);if((!va||!vb)&&!floor)throw err('AI가 인식할 수 있는 다른 단어를 입력해 주세요.');return combinedScore(a,b,va&&vb?rawSimilarity(va,vb):null)}
async function aiReveal(secret,used,profile){const m=await loadModel(),v=m.vector(secret);if(!v&&!LEXICAL_POOL.includes(norm(secret)))throw err('AI가 인식할 수 없는 제시어예요.');const blocked=new Set([secret,...used].map(norm));let best=null,bestScore=-Infinity;for(const w of new Set([...m.pool,...(await loadWordPools()).mixed])){if(blocked.has(norm(w))||!usableWord(w))continue;const x=m.vector(w),floor=lexicalFloor(secret,w);if((!v||!x)&&!floor)continue;const score=calibratedScore(combinedScore(secret,w,v&&x?rawSimilarity(v,x):null),secret,w,profile);if(score>bestScore){best=w;bestScore=score}}if(!best)throw err('추가 힌트를 찾지 못했어요.',502);return best}
// Calibration is a room-local feedback layer; no model weights are retrained.
// Browser stores only revealed word pairs and bounded offsets, never identity or tokens.
const MAX_PROFILE=500, MAX_DELTA=24;
function pairKey(a,b){return JSON.stringify([norm(a),norm(b)].sort())}
function profileFrom(input){const out=new Map();if(!Array.isArray(input))return out;for(const row of input.slice(-MAX_PROFILE)){if(!Array.isArray(row)||row.length!==3)continue;const [a,b,d]=row;if(typeof a!=='string'||typeof b!=='string'||a.length>30||b.length>30||!Number.isInteger(d)||Math.abs(d)>MAX_DELTA||!norm(a)||!norm(b)||norm(a)===norm(b))continue;try{word(a);word(b)}catch{continue}if(d)out.set(pairKey(a,b),d)}return out}
function profileTo(map){return [...map].map(([k,d])=>[...JSON.parse(k),d])}
function calibratedScore(base,a,b,profile){const d=profile?.get(pairKey(a,b))||0;return Math.round(Math.min(99.9,Math.max(0,base+d))*10)/10}
function applyConsensus(profile,a,b,votes){if(votes[0]!==votes[1]||![-1,1].includes(votes[0]))return false;const k=pairKey(a,b),v=Math.max(-MAX_DELTA,Math.min(MAX_DELTA,(profile.get(k)||0)+votes[0]*12));if(profile.get(k)===v)return false;profile.delete(k);if(v)profile.set(k,v);while(profile.size>MAX_PROFILE)profile.delete(profile.keys().next().value);return true}
function createServer({similarity=aiSimilarity,reveal=aiReveal,wordPools=null}={}){
 const rooms=new Map(), rates=new Map();
 const getPools=()=>wordPools?Promise.resolve(wordPools):similarity===aiSimilarity?loadWordPools():Promise.resolve(fallbackPools());
 function envelopes(r){const a=roomDraw(r,5);r.players[0].choices=a;r.players[1].choices=roomDraw(r,5,a)}
 function get(code){let r=rooms.get(code);if(!r||Date.now()-r.touched>TTL)throw err('방이 없거나 만료되었어요.',404);return r}
 function auth(r,t){let i=r.players.findIndex(p=>p.token===t);if(i<0)throw err('입장 정보가 유효하지 않아요.',401);return i}
 function fresh(r){r.review=new Map();r.secret=null;r.hints=[];r.guesses=[];r.result=null;r.stage=1;r.phase='choose';r.host=(r.firstHost+r.round-1)%2;r.candidate=r.mode==='random'?roomDraw(r,1)[0]:null;}
 function restart(r,swap=false){
  const firstHost=swap?1-r.firstHost:r.firstHost;
  // Draw before changing the room, so a failed draw never clears the current game.
  const next={...r,firstHost,round:1,used:[],players:r.players.map(p=>({...p,score:0,choices:[]}))};
  if(next.mode==='original')envelopes(next);fresh(next);Object.assign(r,next);
 }
 function finish(r,correct,points){const winner=correct?1-r.host:r.host;r.phase='result';r.result={winner,correct,secret:r.secret,points};r.recent=mergeHistory(r.recent,[r.secret]);r.used.push(norm(r.secret));}
 function view(r,i){return {code:r.code,me:i,round:r.round,maxRounds:settings(r).rounds,maxStages:settings(r).stages,match:r.match,maxHints:MAX_HINTS,stage:r.stage||1,multiplier:multiplier(r),mode:r.mode,difficulty:r.difficulty,poolCount:r.pools[r.difficulty]?.length||r.pools.mixed.length,totalWords:r.pools.mixed.length,recentWords:r.recent,host:r.host,phase:r.phase,players:r.players.map(({name,score})=>({name,score})),secret:i===r.host||r.phase==='result'?r.secret:null,candidate:i===r.host?r.candidate:null,choices:i===r.host&&r.phase==='choose'&&r.mode==='original'?r.players[i].choices:[],hints:r.hints,guesses:r.guesses,result:r.result,busy:r.busy||false,aiConfigured:true,learning:r.learning,learnedCount:r.profile.size,profile:profileTo(r.profile),review:r.phase==='result'?r.hints.map((h,j)=>({index:j,mine:r.review.get(j)?.votes[i]??null,agreed:r.review.get(j)?.votes.every(v=>v!==null)??false,applied:r.review.get(j)?.applied??false})):[]};}
 function rate(req,kind){const k=(req.socket.remoteAddress||'local')+kind;let now=Date.now(),a=rates.get(k)||{count:0,until:now+60000};if(now>a.until)a={count:0,until:now+60000};if(++a.count>40)throw err('요청이 너무 많아요. 잠시 후 다시 시도해 주세요.',429);rates.set(k,a)}
 const timer=setInterval(()=>{let now=Date.now();for(const [c,r] of rooms)if(now-r.touched>TTL)rooms.delete(c);for(const [k,v] of rates)if(now>v.until)rates.delete(k)},60000);timer.unref();
 const server=http.createServer(async(req,res)=>{try{
 const u=new URL(req.url,'http://localhost');
 if(u.pathname==='/health'){return send(res,200,{ok:true,aiModel:'V6 adaptive lexical calibration',aiReady:modelReady,modelReport,wordBank:wordReport})}
 if(!u.pathname.startsWith('/api/')){if(req.method!=='GET')return send(res,405,{error:'허용되지 않는 요청'});const file={'/':'index.html','/app.js':'app.js','/style.css':'style.css'}[u.pathname];if(!file)return send(res,404,{error:'페이지 없음'});const content={'index.html':'text/html; charset=utf-8','app.js':'application/javascript; charset=utf-8','style.css':'text/css; charset=utf-8'}[file];res.writeHead(200,{'Content-Type':content,'Cache-Control':'no-store','X-Content-Type-Options':'nosniff','Referrer-Policy':'no-referrer','Content-Security-Policy':"default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self'; connect-src 'self'; img-src 'self' data:; base-uri 'none'; frame-ancestors 'none'"});return res.end(fs.readFileSync(path.join(__dirname,'public',file)))}
 if(req.method==='POST'&&!String(req.headers['content-type']||'').startsWith('application/json'))throw err('JSON 요청만 허용됩니다.',415);
 const action=u.pathname.slice(5),b=req.method==='POST'?await body(req):{};
 if(action==='create'&&req.method==='POST'){rate(req,'create');if(rooms.size>=500)throw err('방이 가득 찼어요.',503);let code;do{code=crypto.randomBytes(5).toString('hex').toUpperCase()}while(rooms.has(code));const p={name:clean(b.name,16)||'플레이어 1',token:token(),score:0,choices:[]};const pools=await getPools();let r={code,pools,match:matchOf(b.match),firstHost:0,difficulty:difficultyOf(b.difficulty),recent:historyFrom(b.recent),used:[],mode:['original','random','free'].includes(b.mode)?b.mode:'original',stage:1,players:[p],round:1,host:0,phase:'waiting',secret:null,candidate:null,hints:[],guesses:[],result:null,learning:b.learning!==false,profile:b.learning===false?new Map():profileFrom(b.profile),review:new Map(),touched:Date.now()};rooms.set(code,r);return send(res,200,{token:p.token,state:view(r,0)})}
 if(action==='join'&&req.method==='POST'){rate(req,'join');const r=get(clean(b.code).toUpperCase());if(r.players.length>=2)throw err('이미 두 명이 입장했어요.',409);const p={name:clean(b.name,16)||'플레이어 2',token:token(),score:0,choices:[]};r.recent=mergeHistory(r.recent,historyFrom(b.recent));if(r.learning){for(const [k,d] of profileFrom(b.profile)){if(!r.profile.has(k)&&r.profile.size<MAX_PROFILE)r.profile.set(k,d)}}r.players.push(p);if(r.mode==='original')envelopes(r);fresh(r);r.touched=Date.now();return send(res,200,{token:p.token,state:view(r,1)})}
 const r=get(clean(u.searchParams.get('code')||b.code).toUpperCase());const i=auth(r,(req.headers.authorization||'').replace(/^Bearer /,''));r.touched=Date.now();
 if(action==='state'&&req.method==='GET')return send(res,200,view(r,i));
 if(req.method!=='POST')throw err('허용되지 않는 요청',405);
 if(r.busy)throw err('AI가 유사도를 계산하는 중이에요.',409);
 const isHost=i===r.host, phase=r.phase;
 if(action==='start'&&isHost&&phase==='choose'){
  const w=word(r.mode==='random'?r.candidate:b.word);if(r.mode==='original'){const index=r.players[i].choices.indexOf(w);if(index<0)throw err('봉투 속 단어를 선택하세요.');r.players[i].choices.splice(index,1)}if(similarity===aiSimilarity&&r.mode==='free'){r.busy=true;try{const m=await loadModel();if(!m.vector(w)&&!LEXICAL_POOL.includes(norm(w)))throw err('AI가 인식할 수 있는 다른 제시어를 선택해 주세요.');}finally{r.busy=false}}r.secret=w;r.candidate=null;r.phase='hint';
 }
 else if(action==='hint'&&isHost&&phase==='hint'){
  const w=word(b.word);if(norm(w)===norm(r.secret))throw err('정답 자체를 힌트로 낼 수 없어요.');if(r.hints.some(h=>norm(h.word)===norm(w)))throw err('이미 공개한 힌트예요.');
  r.busy=true;try{const score=calibratedScore(await similarity(r.secret,w),r.secret,w,r.profile);if(!Number.isFinite(score)||score<0||score>100)throw err('AI 점수 오류',502);const count=r.hints.filter(h=>h.stage===r.stage&&!h.auto).length+1;let extra=null;if(score<95&&count===MAX_HINTS){const used=[...r.hints.map(h=>h.word),w];const autoWord=await reveal(r.secret,used,r.profile);if([r.secret,...used].some(x=>norm(x)===norm(autoWord)))throw err('AI 추가 힌트 오류',502);const extraScore=calibratedScore(await similarity(r.secret,autoWord),r.secret,autoWord,r.profile);if(!Number.isFinite(extraScore)||extraScore<0||extraScore>100)throw err('AI 점수 오류',502);extra={word:autoWord,score:extraScore,stage:r.stage,auto:true};}r.hints.push({word:w,score,stage:r.stage});if(extra)r.hints.push(extra);if(score>=95||count>=MAX_HINTS)r.phase='guess';}finally{r.busy=false;}
 }
 else if(action==='guess'&&!isHost&&phase==='guess'){
  const w=word(b.word);const correct=norm(w)===norm(r.secret),mult=multiplier(r),points=correct?mult:r.stage*mult;r.guesses.push({word:w,correct,stage:r.stage,points});r.players[correct?i:r.host].score+=points;if(correct||r.stage===settings(r).stages)finish(r,correct,points);else{r.stage++;r.phase='hint'}
 }
 else if(action==='feedback'&&phase==='result'&&r.learning){
  const j=b.index,v=b.vote;if(!Number.isInteger(j)||j<0||j>=r.hints.length||![-1,0,1].includes(v))throw err('유효한 평가를 선택해 주세요.');
  const entry=r.review.get(j)||{votes:[null,null],applied:false};if(entry.votes[i]!==null)throw err('이미 평가한 힌트예요.');
  entry.votes[i]=v;r.review.set(j,entry);if(entry.votes.every(x=>x!==null))entry.applied=applyConsensus(r.profile,r.secret,r.hints[j].word,entry.votes);
 }
 else if(action==='reset'&&i===0&&r.players.length===2){restart(r,false)}
 else if(action==='next'&&phase==='result'&&(isHost||r.round===settings(r).rounds)){
  if(r.round>=settings(r).rounds)restart(r,r.match==='quick');else{r.round++;fresh(r)}
 }
 else throw err('현재는 해당 행동을 할 수 없어요.',409);
 return send(res,200,view(r,i));
 }catch(e){return send(res,e.status||500,{error:e.status?e.message:'서버 처리 중 오류가 발생했어요. 다시 시도해 주세요.'})}});
 server.on('close',()=>clearInterval(timer));return server;
}
if(require.main===module){const port=Number(process.env.PORT)||3000;createServer().listen(port,'0.0.0.0',()=>{console.log('HIDDEN WORD: http://localhost:'+port);loadWordPools().catch(()=>{});});}
module.exports={createServer,draw,historyFrom,mergeHistory,makePools,baseTiers,readLearnerTSV,addFrequencyNouns,usableWord,difficultyOf,cosine,parseWeights,gameScore,rawSimilarity,lexicalFloor,combinedScore,evaluateModel,profileFrom,profileTo,calibratedScore,applyConsensus};
