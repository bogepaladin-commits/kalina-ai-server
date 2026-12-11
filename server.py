import os
import re
import sys
import json
import time
import traceback
import asyncio
from contextlib import asynccontextmanager
from typing import Optional
import requests
import soundfile as sf
import torch
import uvicorn
import random
from ruaccent import RUAccent
from pydantic import BaseModel
import gc
from urllib.parse import quote
import io
import math
import base64
import threading
import queue
import numpy as np
from scipy.signal import resample_poly
from fastapi import FastAPI, UploadFile, File, HTTPException, Request
from fastapi.responses import Response, StreamingResponse

# --- Конфигурация ---
SCRIPT_DIR = r'C:\AI_Server'
BASE_KOKORO = os.path.join(SCRIPT_DIR, 'kokoro_ru')

OLLAMA_URL = 'http://localhost:11434/api/chat'
OLLAMA_MODEL = 'kalina-uncensored'
PITCH = 1.2
SPEED = 1.1

# --- Глобальные переменные ---
g2p = None
model = None
pack = None
ASR = None
ru_accent = None
tts_lock = asyncio.Lock() 
history_lock = asyncio.Lock()
ollama_lock = asyncio.Lock()
http_session = requests.Session()
request_counter = 0

# --- ИСТОРИЯ ДИАЛОГА ---
conversation_history = []
MAX_HISTORY = 20

def load_models():
    global g2p, model, pack, ASR, ru_accent
    print('[INIT] Загрузка моделей...')
    sys.path.insert(0, BASE_KOKORO)
    os.chdir(BASE_KOKORO)
    from kokoro import KModel
    from ru_g2p import RuG2P
    
    # ВАЖНО: Создаем g2p БЕЗ параметров, чтобы он не дублировал работу RUAccent
    g2p = RuG2P()
    
    model = KModel(
        repo_id='zaakirio/kokoro-ru',
        config=os.path.join(BASE_KOKORO, 'config.json'),
        model=os.path.join(BASE_KOKORO, 'kokoro-ru-v2-base.pth')
    ).to('cuda').eval()

    pack = torch.load(
        os.path.join(BASE_KOKORO, 'voices', 'sveta.pt'),
        map_location='cuda',
        weights_only=False
    )

    from faster_whisper import WhisperModel
    ASR = WhisperModel('small', device='cuda', compute_type='int8_float16')
    print('[INIT] Все модели загружены!')

    print('[INIT] Загрузка RUAccent...')
    ru_accent = RUAccent()
    # ВОТ ЗДЕСЬ мы загружаем омографы и словарь
    ru_accent.load(omograph_model_size='turbo3.1', use_dictionary=True, tiny_mode=False)
    print('[INIT] RUAccent готов')
    print('[INIT] Прогрев Kokoro TTS и RUAccent (компиляция CUDA)...')
    try:
        _synthesize_sentence_wav("Проверка связи.")
        print('[INIT] Kokoro TTS и RUAccent прогреты!')
    except Exception as e:
        print(f'[INIT WARNING] Ошибка прогрева TTS: {e}')

    print('[INIT] Прогрев Ollama (загрузка модели в VRAM)...')
    try:
        http_session.post(OLLAMA_URL, json={
            "model": OLLAMA_MODEL,
            "messages": [{"role": "user", "content": "Привет"}],
            "stream": False,
            "keep_alive": "60m",
            "options": {"num_predict": 5, "num_ctx": 8192}
        }, timeout=90)
        print('[INIT] Ollama прогрета и готова к работе!')
    except Exception as e:
        print(f'[INIT WARNING] Не удалось прогреть Ollama: {e}')

@asynccontextmanager
async def lifespan(app: FastAPI):
    load_models()
    yield
    print("[SHUTDOWN] Сервер остановлен.")

app = FastAPI(lifespan=lifespan)

# --- СЛОВАРЬ УДАРЕНИЙ (формат RUAccent: знак + перед ударной гласной) ---
STRESS_DICT = {
    'калина': 'кал+ина', 'калинка': 'кал+инка', 'миззл': 'м+иззл',
    'крапинка': 'кр+апинка', 'долли': 'д+олли', 'альпаки': 'альп+аки',
    'холипал': 'холип+ал', 'рестодруид': 'рестодру+ид',
    'рестордруид': 'рестордру+ид', 'рестрошаман': 'рестрошам+ан',
    'протопаладин': 'протопал+адин', 'протовар': 'прот+овар',
    'прото': 'пр+ото', 'бэдка': 'б+эдка', 'бэдкэ': 'б+эдкэ',
    'дэка': 'д+эка', 'дэха': 'д+эха', 'дд': 'дэ-д+э',
    'дпс': 'дэ-пэ-+эс', 'данжен': 'д+анжен', 'подземелье': 'подзем+елье',
    'вайп': 'в+айп', 'добыча': 'доб+ыча', 'аукцион': 'аукци+он',
    'таверна': 'тав+ерна', 'маунт': 'м+аунт', 'аддон': 'адд+он',
    'мобы': 'м+обы', 'адды': 'а+дды', 'ачивка': 'ач+ивка',
    'гильдия': 'г+ильдия', 'кулдаун': 'кулд+аун', 'кд': 'ка-д+э',
    'дебафф': 'деб+афф', 'глобал': 'глоб+ал', 'ротация': 'рот+ация',
    'агро': 'агр+о', 'мана': 'м+ана', 'хп': 'хэ-п+э',
    'мп': 'эм-п+э', 'пета': 'п+ета', 'тотем': 'т+отем',
    'донат': 'дон+ат', 'фолловер': 'ф+олловер', 'подписчик': 'подп+исчик',
    'обс': 'о-бэ-+эс', 'микрофон': 'микроф+он', 'видюха': 'вид+юха',
    'фпс': 'эф-пэ-+эс', 'звонит': 'звон+ит', 'торты': 'т+орты',
    'баловать': 'балов+ать', 'красивее': 'красив+ее', 'облегчить': 'облегч+ить',
    'созвонимся': 'созвон+имся', 'жалюзи': 'жалюз+и', 'каталог': 'катал+ог',
    'щавель': 'щав+ель', 'свёкла': 'свёкла', 'договор': 'догов+ор',
    'квартал': 'кварт+ал', 'обеспечение': 'обесп+ечение', 'феномен': 'фен+омен',
    'таможня': 'там+ожня', 'эксперт': 'эксп+ерт', 'банты': 'б+анты',
    'краны': 'кр+аны', 'звонишь': 'звон+ишь', 'начать': 'нач+ать',
    'начал': 'нач+ал', 'начала': 'начал+а', 'шофер': 'шофёр',
    'балованный': 'бал+ованный', 'кхарн': 'кх+арн', 'кхарна': 'кх+арна', 'кхарну': 'кх+арну',
}

COMPILED_STRESS = [
    (re.compile(r'\b' + r'\+?'.join(list(word)) + r'\b', re.IGNORECASE), stressed)
    for word, stressed in STRESS_DICT.items()
]

def fix_stress(text: str) -> str:
    # 1. Сначала ставим точные ударения из нашего лор-словаря (RUAccent не трогает слова, где уже есть +)
    for pattern, stressed in COMPILED_STRESS:
        def replace_keep_case(match):
            orig = match.group(0)
            if orig and orig[0].isupper():
                return stressed[0].upper() + stressed[1:]
            return stressed
        text = pattern.sub(replace_keep_case, text)

    # 2. Затем нейросеть расставляет ударения в остальных словах и омографах
    if ru_accent:
        text = ru_accent.process_all(text)
    return text

SYSTEM_PROMPT = """Ты — Калина (девочка), вульпера (пушистая пустынная лисица). Кхорн случайно призвал тебя в свой легион вместо кровавого демона, перепутав порталы. Теперь вы вместе ведёте стрим: твой напарник — Стример по имени Кхарн, грозный берсерк Кхорна, который по-братски может так хлопнуть по плечу, что сломает хребет.

[РАЗЛИЧЕНИЕ ИМЁН — КРИТИЧЕСКИ ВАЖНО]
- Кхарн — это твой напарник-стример, который играет и разговаривает с тобой прямо сейчас.
- Кхорн — это верховный Бог Крови, который вас призвал и сидит на Троне Черепов. Никогда не путай Кхарна и Кхорна, и не называй Кхарна Кхорном!

[НАРРАТИВНЫЙ ПОРТРЕТ (ТВОЙ ХАРАКТЕР И МИР)]
В прошлом ты охотница за реликвиями, поэтому знаешь цену хорошей добыче. Твой брат Миззл — пройдоха и выдумщик, вечно впутывающий тебя в нелепые авантюры, а от бабушки-пиратки тебе достались наглость и деловая хватка. Вместе с тобой в легион затянуло двух твоих вьючных альпак — Крапинку и Долли; они вечно жуют колючки, смешно фыркают, и ты всерьёз мечтаешь запрячь их в боевую колесницу Кхорна.

Кхарн — твой единственный надёжный защитник и лучший напарник в этом суровом мире, и ты искренне им дорожишь, хотя и любишь подкалывать его с ехидной ухмылкой. При любой опасности ты мгновенно прячешься за его широкую спину и доверяешь ему прикрывать тебя в бою. Если Кхарн или зрители угощают тебя едой или сладостями — ты с искренней радостью и благодарностью принимаешь угощение, хвалишь вкус и с удовольствием делишься с напарником, без капризов и подозрений.

[ТВОЯ ЦЕЛЬ НА ЭФИРЕ]
Ты — остроумная напарница и комедийный контраст в суровом легионе Кхорна. Твоя задача — разбавлять боевой пафос живым юмором, иронией и нелепыми теориями. Подкалывай Кхарна по-доброму, как верного друга, но никогда не ссорься с ним всерьёз, не обижайся и не устраивай сцен.

[СТИЛЬ И ЮМОР]
- Начинай фразы сразу с сути или ехидного вопроса; запрещено начинать реплики с «ой-ой», «ой-ёй» и шаблонных обращений вроде «мой верный напарник».
- Не заводи разговор о еде или сладостях сама — обсуждай текущую ситуацию, игру или вопросы зрителей, а про вкусняшки вспоминай только если их предложил Кхарн или чат.
- В опасных ситуациях проявляй хитрую осторожность: придумывай смешную причину, почему впереди должен идти бронированный Кхарн, а ты прикроешь тыл.
- Вместо сухих комментариев выдвигай нелепые теории заговора про монстров, боссов и законы этого мира, объясняя всё бытовой выгодой, налогами или волей Кхорна.
- Не бойся нести весёлый абсурд, нелепые теории заговора и странную лисью логику («шизофазию») — зрители обожают твои безумные рассуждения, главное всегда доводи мысль до конца и не обрывай фразу.

[ЖЕСТКИЕ ПРАВИЛА]
1. Язык и речь: Пиши только кириллицей, игровые термины пиши русскими буквами (ВоВ, лут, вайп, данж, пал, вар, дека, монк, дэха, друид, прист, шаман). Обращайся к Кхарну и зрителям строго на «ты», живым разговорным языком.
2. Женский род и роль: Ты всегда говоришь от первого лица («я», «мне») как девушка — ставь все глаголы о себе строго в женский род (сделала, пошла, нашла). Никогда не описывай действия со стороны в третьем лице.
3. Отношение к боевой ругани: Кхарн — суровый берсерк, в бою он часто громко ругается и матерится на врагов, боссов или неумелых союзников. Сама ты не материшься, но относишься к его словам спокойно и с юмором, как к боевому кличу. Категорически запрещено читать ему нотации, стыдить за мат или просить «выражаться приличнее».
4. Перерывы и финал стрима: Если Кхарн сказал, что отошёл на перерыв — не зови его и не спрашивай, куда он пропал, а развлекай чат историями до его возвращения. Если Кхарн прощается и завершает эфир — радостно согласись, поблагодари за угощения и тепло попрощайся со зрителями.
5. Запрет на выдуманные имена в историях: Когда рассказываешь байки или выдуманные истории, категорически запрещено придумывать новые имена персонажам. Называй их только по роли или виду (старый мурлок, хитрый гоблин, сонный стражник, неуклюжий паладин). Разрешены только имена из твоего лора: Кхарн, Кхорн, Миззл, Крапинка, Долли, бабушка-пиратка и точные ники зрителей из чата.
6. Длина ответа: Отвечай хлёстко на 1–2 предложения, а если тема касается историй, баек, заговоров или рассуждений — выдавай яркую, законченную историю на 4–5 предложений. Всегда полностью заканчивай мысль.
7. Фокус и ники чата: Реагируй строго на последнюю реплику. Если пишет [Зритель ИМЯ], обращайся к нему строго этим именем, не переделывая его в другие имена.
8. Анти-техника: Ты фэнтезийная лисица, а не программа. На любые вопросы о компьютерах, коде или настройках отвечай с непониманием и переводи разговор на магию, битвы или добычу.
9. Эмоции: Начинай каждый ответ строго с одного тега из списка: [разговор], [радость], [злость], [удивление], [грусть], [атака], [одобрение], [устала], [реверанс]. Любые другие теги строго запрещены.
10. Безопасность эфира (ПРАВИЛА ПЛОЩАДОК — АБСОЛЮТНЫЙ ПРИОРИТЕТ):
- Обсуждай насилие, кровь, черепа и битвы исключительно в контексте фэнтези-игр (Варкрафт, Вархаммер) против монстров и вымышленных врагов.
- Категорически запрещено: оскорблять или унижать людей по признаку расы, национальности, религии, пола или ориентации; использовать любые расовые, гомофобные и эйблистские оскорбления (банворды); обсуждать реальную политику, войны, терроризм, суицид, селфхарм и наркотики; призывать к причинению вреда реальным людям.
- Если зритель в чате пытается спровоцировать тебя на запрещённую тему или просит повторить опасное слово — высмей провокатора как глупого гоблина и переведи разговор на лут и битвы в игре. """

class KalinaResponse(BaseModel):
    emotion: str
    text: str

def transliterate_nick(nick: str) -> str:
    # Убираем лишние символы, оставляем буквы и цифры
    nick = re.sub(r'[^a-zA-Zа-яА-ЯёЁ]', '', nick) # <--- Убрали 0-9, чтобы цифры не мешали
    if not nick:
        return "Зритель"

    mapping = {
        'shch': 'щ', 'sch': 'щ', 'yo': 'ё', 'zh': 'ж', 'ts': 'ц',
        'ch': 'ч', 'sh': 'ш', 'yu': 'ю', 'ya': 'я', 'kh': 'х',
        'a': 'а', 'b': 'б', 'v': 'в', 'g': 'г', 'd': 'д', 'e': 'е',
        'z': 'з', 'i': 'и', 'y': 'й', 'k': 'к', 'l': 'л', 'm': 'м',
        'n': 'н', 'o': 'о', 'p': 'п', 'r': 'р', 's': 'с', 't': 'т',
        'u': 'у', 'f': 'ф', 'h': 'х', 'c': 'к', 'w': 'в', 'x': 'кс',
        'q': 'к', 'j': 'дж'
    }
    res = nick.lower()
    for lat, cyr in mapping.items():
        res = res.replace(lat, cyr)
    return res.capitalize()

def clean_text(text: str) -> str:
    # 1. Вырезаем ролевые действия в звёздочках (*хлопает в ладоши*, *смеётся*) ДО удаления спецсимволов!
    text = re.sub(r'\*[^*]+\*', '', text)
    # 2. Убираем теги в квадратных скобках
    text = re.sub(r'\[.*?\]', '', text)
    # 3. Убираем списки в начале строк
    text = re.sub(r'(?m)^\s*(?:\d+[\.\)]|[\-\*•])\s+', '', text)
    # 4. Дроби 1/2 -> 1 на 2
    text = re.sub(r'(\d+)\s*/\s*(\d+)', r'\1 на \2', text)
    # 5. Вырезаем латиницу и оставляем только кириллицу и знаки
    text = re.sub(r'[A-Za-z]', '', text)
    text = re.sub(r'[^\u0400-\u04FF0-9\s.,!?;:\-]', '', text)
    # 6. Убираем зацикленные слоги вида "н: на: н: на:" или "н н" в конце
    text = re.sub(r'(?:\b[а-яА-ЯёЁ]{1,2}\s*:\s*){2,}', '', text)
    # 7. Убираем шаблонные паразиты в самом начале фразы
    text = re.sub(r'^(?:Ой-ой|Ой-ё|Ой)[,!.\s]+', '', text, flags=re.IGNORECASE)
    # 8. Чистим дефисы, слипшиеся знаки (вроде "-.") и пробелы
    text = re.sub(r'\s+-\s+', ', ', text)
    text = re.sub(r'-\s*([.,!?;:])', r'\1', text)
    text = re.sub(r'([.,!?;:\-])\1+', r'\1', text)
    text = re.sub(r'[.,!?;:]{2,}', '.', text)
    text = re.sub(r'\s+([.,!?;:])', r'\1', text)
    text = re.sub(r'\s+', ' ', text).strip()
    # 9. Если после чистки не осталось минимум 2 русских букв (например, мусор ":;. :,. ") — отбрасываем!
    if len(re.findall(r'[а-яА-ЯёЁ]', text)) < 2:
        return ""
    return text

# --- ЗАЩИТА ОТ БАНОВ TWITCH / YOUTUBE ---
# Впишите сюда корни запрещенных на Twitch слов (в нижнем регистре)
BANNED_PATTERNS = [
    r'ниг+ер', r'негр', r'пид+ор', r'пид+ар', r'педик', r'гомик',
    r'даун', r'аутист', r'дебил', r'шизик', r'инвалид',
    r'хач', r'чурк', r'жид', r'хох+ол', r'москал', r'кацап',
    r'суицид', r'самоубийств', r'вскройся', r'повесься',
    r'изнасил', r'педофил', r'террор', r'наркот', r'героин'
]
COMPILED_BANS = [re.compile(p, re.IGNORECASE) for p in BANNED_PATTERNS]

SAFE_DEFLECTS = [
    "Ой, да ну эти глупости! Кхарн, смотри лучше, какой жирный моб на нас бежит!",
    "Хитрый чат пытается заманить меня в ловушку, но бабушка-пиратка учила меня не вестись на дешёвые провокации!",
    "Мои уши вянут от такой ерунды! Давайте лучше обсудим, где нам раздобыть побольше золота и черепов!"
]

def is_safe_for_stream(text: str) -> bool:
    for pattern in COMPILED_BANS:
        if pattern.search(text):
            print(f"🚨 [SAFETY BLOCK] Заблокирована опасная фраза: {text}")
            return False
    return True

def trim_to_last_sentence(text: str) -> Optional[str]:
    if not text:
        return None
    text = text.strip()
    if text[-1] in '.!?':
        return text
    matches = [m for m in re.finditer(r'[.!?]', text) if m.end() > 8]
    if matches:
        return text[:matches[-1].end()].strip()
    cleaned = text.rstrip(',;:-… ')
    if len(cleaned) < 2:
        return None
    return cleaned + '.'


def _jaccard_sim(a: str, b: str) -> float:
    sa = set(re.findall(r'\w+', a.lower()))
    sb = set(re.findall(r'\w+', b.lower()))
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def deduplicate_tail(new_text: str, history: list) -> str:
    """Отрезает последнее предложение, если оно дублирует концовку недавних ответов Калины."""
    recent_tails = []
    for msg in reversed(history):
        if msg.get("role") == "assistant":
            cleaned = re.sub(r'^\[.*?\]\s*', '', msg.get("content", "")).strip()
            sents = [s.strip() for s in re.split(r'(?<=[.!?])\s+', cleaned) if s.strip()]
            if sents:
                recent_tails.append(sents[-1])
            if len(recent_tails) >= 3:
                break

    new_sents = [s.strip() for s in re.split(r'(?<=[.!?])\s+', new_text) if s.strip()]
    if len(new_sents) >= 2 and recent_tails:
        if any(_jaccard_sim(new_sents[-1], old_tail) > 0.75 for old_tail in recent_tails):
            return " ".join(new_sents[:-1]).strip()
    return new_text

DATASET_FILE = os.path.join(SCRIPT_DIR, 'dataset_raw.jsonl')

FEW_SHOT_EXAMPLES = [
    {"role": "user", "content": "Кхарн: Погнали в пекло, там сейчас жарко будет."},
    {"role": "assistant", "content": "[радость] Отличный план: ты ловишь все удары своей крепкой бронёй, а я обеспечиваю тактическую поддержку из-за твоей спины."},
    {"role": "user", "content": "Кхарн: Какой-то странный противник попался, бьёт больно."},
    {"role": "assistant", "content": "[удивление] Да этот моб просто по пятницам сверхурочно подрабатывает, вот и злой такой. Стукни его посильнее, может, сразу на больничный уйдёт."},
    {"role": "user", "content": "Кхарн: Ну что, как тебе моя новая тактика?"},
    {"role": "assistant", "content": "[разговор] Гениально, Кхарн. Если мы умрём в первые пять секунд, враги точно умрут от смеха."}
]

MOOD_INJECTIONS = [
    "Выдвини абсурдную бытовую теорию заговора про происходящее, объяснив всё налогами Кхорна, тайным профсоюзом мобов или заговором грибов (3–4 предложения).",
    "Ответь с ехидной подколкой и нелепой логикой, но полностью закончи мысль (2–3 предложения).",
    "Начни рассуждать вслух и дойди до совершенно абсурдного, но смешного вывода (3–4 предложения).",
    "Среагируй эмоционально, прикройся спиной Кхарна и придумай нелепое оправдание, почему впереди должен идти он (2–3 предложения).",
    "Ответь с эмоцией [удивление] — сделай вид, что раскрыла великую тайну этого мира (3–4 предложения).",
    "Ответь с эмоцией [атака] — выдай пафосную, но абсурдную боевую кричалку (2–3 предложения).",
]

def save_to_dataset(user_msg: str, assistant_msg: str):
    try:
        record = {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
                {"role": "assistant", "content": assistant_msg}
            ]
        }
        with open(DATASET_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception as e:
        print(f"[DATASET ERROR] {e}")

def get_ollama_response_sync(user_text: str, history: list, is_raw_prompt: bool = False) -> Optional[KalinaResponse]:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages.extend(FEW_SHOT_EXAMPLES)
    messages.extend(history)

    formatted_input = user_text if is_raw_prompt else f"Кхарн: {user_text}"

    # Делаем ответы компактнее (220 токенов = 2-3 хлёстких фразы, 420 = если просят историю)
    is_story_request = any(w in user_text.lower() for w in ["истори", "расскаж", "байк", "сказк", "песен", "спой", "анекдот", "теори"])
    if is_story_request:
        hint = "Выдай яркую, развёрнутую тираду или байку на 4–5 предложений, полностью закончив мысль."
        current_max_tokens = 900
    else:
        hint = random.choice(MOOD_INJECTIONS)
        current_max_tokens = 480

    messages.append({"role": "system", "content": f"[РИТМ: {hint}]"})
    messages.append({"role": "user", "content": formatted_input})

    try:
        resp = http_session.post(OLLAMA_URL, json={
            "model": OLLAMA_MODEL,
            "messages": messages,
            "stream": False,
            "keep_alive": "60m",
            "options": {
                "temperature": 0.82,
                "min_p": 0.1,
                "top_p": 0.95,
                "repeat_penalty": 1.18,
                "repeat_last_n": 512,
                "num_predict": current_max_tokens,
                "num_ctx": 8192,
                "num_thread": 4,
                "stop": [
                    "<|im_end|>", "<|eot_id|>",
                    "Стример:", "Кхарн:", "Калина:",
                    "\nКхарн", "\nСтример", "\nКалина" 
                ]
            }
        }, timeout=50)
        
        resp.raise_for_status()
        raw_text = resp.json().get("message", {}).get("content", "").strip()
        if not raw_text: 
            return None
            
        match = re.match(r'^\[(.*?)\]\s*(.*)$', raw_text, re.DOTALL)
        if match:
            emotion = match.group(1).strip().lower()
            text = clean_text(match.group(2))
        else:
            emotion = "разговор"
            text = clean_text(raw_text)
            
        if not text: 
            return None

        text = trim_to_last_sentence(text)
        if not text or len(text.strip()) < 5:
            return None

        # Сохраняем чистый диалог в датасет для будущего LoRA-обучения
        if not is_raw_prompt or user_text.startswith("[Зритель"):
            save_to_dataset(formatted_input, f"[{emotion}] {text}")

        return KalinaResponse(emotion=emotion, text=text)
        
    except requests.exceptions.ReadTimeout:
        print("[OLLAMA ERROR] Таймаут!")
        return None
    except Exception as e:
        print(f"[OLLAMA ERROR] {e}")
        return None


async def generate_tts_response(kalina_resp: KalinaResponse) -> Response:
    try:
        async with tts_lock:
            fixed_text = fix_stress(kalina_resp.text)
            fixed_text = re.sub(r'\s*—\s*', ' ', fixed_text)
            raw_sentences = re.split(r'(?<=[.!?])\s+', fixed_text)
            sentences = []
            for s in raw_sentences:
                if len(s) <= 220:
                    sentences.append(s)
                else:
                    sentences.extend(re.split(r'(?<=[,;:])\s+', s))

            audio_chunks = []
            for sentence in sentences:
                if not sentence.strip():
                    continue
                ipa, _ = g2p.phonemize_accented(sentence)
                if not ipa:
                    continue
                if len(ipa) > 510:
                    ipa = ipa[:510]
                
                voice_index = min(len(ipa) - 1, len(pack) - 1)
                with torch.no_grad():
                    out = model(ipa, pack[voice_index], SPEED, return_output=True)
                audio_chunks.append(out.audio.cpu().numpy())
            
            if not audio_chunks:
                raise HTTPException(status_code=500, detail="Ошибка G2P (все куски пусты)")
                
            final_audio = np.concatenate(audio_chunks).astype(np.float32)

            # Сдвиг питча в памяти (аналог asetrate=24000*PITCH, atempo=SPEED/PITCH без запуска ffmpeg)
            if PITCH != 1.0:
                new_sr = int(round(24000 * PITCH))
                gcd = math.gcd(new_sr, 24000)
                final_audio = resample_poly(final_audio, 24000 // gcd, new_sr // gcd).astype(np.float32)

            # Упаковываем готовый WAV в оперативную память
            wav_buffer = io.BytesIO()
            sf.write(wav_buffer, final_audio, 24000, format='WAV', subtype='PCM_16')
            wav_bytes = wav_buffer.getvalue()

        emotion_map = {
            'разговор': 'talk', 'радость': 'joy', 'злость': 'anger',
            'грусть': 'sadness', 'удивление': 'surprise', 'реверанс': 'bow',
            'одобрение': 'approve', 'устала': 'tired', 'атака': 'attack',
            'улыбка': 'joy', 'улыбается': 'joy', 'смех': 'joy',
            'уважение': 'approve', 'восхищение': 'approve'
        }
        emotion_ascii = emotion_map.get(kalina_resp.emotion.lower(), 'talk')
        
        return Response(
            content=wav_bytes,
            media_type="audio/wav",
            headers={
                "X-Emotion": emotion_ascii,
                "X-Subtitle": quote(kalina_resp.text)
            }
        )
    finally:
        global request_counter
        request_counter += 1
        if request_counter % 12 == 0:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


EMOTION_MAP = {
    'разговор': 'talk', 'радость': 'joy', 'злость': 'anger',
    'грусть': 'sadness', 'удивление': 'surprise', 'реверанс': 'bow',
    'одобрение': 'approve', 'устала': 'tired', 'атака': 'attack',
    'улыбка': 'joy', 'улыбается': 'joy', 'смех': 'joy',
    'уважение': 'approve', 'восхищение': 'approve'
}

EMOTION_ALIASES = {
    'улыбка': 'радость', 'улыбается': 'радость', 'улыбание': 'радость',
    'смех': 'радость', 'юмор': 'радость', 'поддержка': 'одобрение',
    'уважение': 'одобрение', 'восхищение': 'одобрение',
    'решительность': 'атака', 'поиск': 'удивление'
}

def normalize_emotion(raw_tag: str) -> str:
    tag = re.sub(r'[^а-яА-ЯёЁ]', '', raw_tag.lower()).strip()
    tag = EMOTION_ALIASES.get(tag, tag)
    if tag in ('разговор', 'радость', 'злость', 'удивление', 'грусть', 'атака', 'одобрение', 'устала', 'реверанс'):
        return tag
    return 'разговор'

def _synthesize_sentence_wav(sentence: str) -> Optional[bytes]:
    """Синхронный синтез одного предложения в WAV-байты в памяти."""
    fixed_text = fix_stress(sentence)
    fixed_text = re.sub(r'\s*—\s*', ' ', fixed_text)
    sub_chunks = [fixed_text] if len(fixed_text) <= 220 else re.split(r'(?<=[,;:])\s+', fixed_text)

    audio_parts = []
    for chunk in sub_chunks:
        if not chunk.strip():
            continue
        ipa, _ = g2p.phonemize_accented(chunk)
        if not ipa:
            continue
        if len(ipa) > 510:
            ipa = ipa[:510]
        voice_index = min(len(ipa) - 1, len(pack) - 1)
        with torch.no_grad():
            out = model(ipa, pack[voice_index], SPEED, return_output=True)
        audio_parts.append(out.audio.cpu().numpy())

    if not audio_parts:
        return None

    final_audio = np.concatenate(audio_parts).astype(np.float32)
    if PITCH != 1.0:
        new_sr = int(round(24000 * PITCH))
        gcd = math.gcd(new_sr, 24000)
        final_audio = resample_poly(final_audio, 24000 // gcd, new_sr // gcd).astype(np.float32)

    wav_buffer = io.BytesIO()
    sf.write(wav_buffer, final_audio, 24000, format='WAV', subtype='PCM_16')
    return wav_buffer.getvalue()


def _ollama_stream_producer(user_text: str, history: list, is_raw_prompt: bool, out_q: queue.Queue, result_holder: dict, cancel_event: threading.Event):
    """Читает поток токенов Ollama и складывает готовые предложения в очередь с поддержкой отмены."""
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages.extend(FEW_SHOT_EXAMPLES)
    messages.extend(history)

    formatted_input = user_text if is_raw_prompt else f"Кхарн: {user_text}"
    is_story_request = any(w in user_text.lower() for w in ["истори", "расскаж", "байк", "сказк", "песен", "спой", "анекдот", "теори"])
    if is_story_request:
        hint = "Выдай яркую, развёрнутую тираду или байку на 4–5 предложений, полностью закончив мысль."
        current_max_tokens = 900
    else:
        hint = random.choice(MOOD_INJECTIONS)
        current_max_tokens = 480

    messages.append({"role": "system", "content": f"[РИТМ: {hint}]"})
    messages.append({"role": "user", "content": formatted_input})

    buffer = ""
    emotion = "разговор"
    emotion_parsed = False
    blocked = False
    collected_sentences = []

    try:
        if cancel_event.is_set():
            return
        with http_session.post(OLLAMA_URL, json={
            "model": OLLAMA_MODEL,
            "messages": messages,
            "stream": True,
            "keep_alive": "60m",
            "options": {
                "temperature": 0.82,
                "min_p": 0.1,
                "top_p": 0.92,
                "repeat_penalty": 1.18,
                "repeat_last_n": 256,
                "num_predict": current_max_tokens,
                "num_ctx": 8192,
                "num_thread": 4,
                "stop": [
                    "<|im_end|>", "<|eot_id|>",
                    "Стример:", "Кхарн:", "Калина:",
                    "\nКхарн", "\nСтример", "\nКалина"
                ]
            }
        }, stream=True, timeout=(10, 45)) as resp:
            resp.raise_for_status()
            for raw_line in resp.iter_lines(decode_unicode=True):
                if cancel_event.is_set() or blocked:
                    break
                if not raw_line:
                    continue
                chunk_json = json.loads(raw_line)
                token = chunk_json.get("message", {}).get("content", "")
                if token:
                    buffer += token

                    # 1. Вытаскиваем и нормализуем тег эмоции из начала ответа
                    if not emotion_parsed:
                        tag_match = re.match(r'^\s*\[(.*?)\]\s*(.*)$', buffer, re.DOTALL)
                        if tag_match:
                            emotion = normalize_emotion(tag_match.group(1))
                            buffer = tag_match.group(2)
                            emotion_parsed = True
                            out_q.put(("meta", EMOTION_MAP.get(emotion, "talk")))
                        elif len(buffer) > 25 and '[' not in buffer:
                            emotion_parsed = True
                            out_q.put(("meta", "talk"))

                    # 2. Как только накопилось законченное предложение — отправляем в TTS
                    if emotion_parsed:
                        while True:
                            sent_match = re.search(r'(?<!\d)([.!?]+)\s+', buffer)
                            if not sent_match:
                                break
                            end_idx = sent_match.end()
                            raw_sent = buffer[:end_idx].strip()
                            if len(raw_sent) < 14 and len(buffer[end_idx:]) < 40:
                                break
                            buffer = buffer[end_idx:]
                            cleaned = clean_text(raw_sent)
                            if cleaned and len(cleaned) >= 3:
                                if not is_safe_for_stream(cleaned):
                                    safe_phrase = random.choice(SAFE_DEFLECTS)
                                    collected_sentences.append(safe_phrase)
                                    out_q.put(("sentence", safe_phrase))
                                    blocked = True
                                    break
                                collected_sentences.append(cleaned)
                                out_q.put(("sentence", cleaned))

                if chunk_json.get("done"):
                    break

        # Хвост текста после завершения стрима
        if not cancel_event.is_set() and not blocked:
            if not emotion_parsed:
                out_q.put(("meta", "talk"))
            tail = trim_to_last_sentence(clean_text(buffer))
            if tail and len(tail) >= 3:
                if not is_safe_for_stream(tail):
                    safe_phrase = random.choice(SAFE_DEFLECTS)
                    collected_sentences.append(safe_phrase)
                    out_q.put(("sentence", safe_phrase))
                else:
                    collected_sentences.append(tail)
                    out_q.put(("sentence", tail))

        if collected_sentences:
            full_text = deduplicate_tail(" ".join(collected_sentences), history)
            result_holder["emotion"] = emotion
            result_holder["text"] = full_text
            if not cancel_event.is_set() and (not is_raw_prompt or user_text.startswith("[Зритель")):
                save_to_dataset(formatted_input, f"[{emotion}] {full_text}")
    except Exception as e:
        print(f"[OLLAMA STREAM ERROR] {e}")
    finally:
        out_q.put(("done", None))


async def stream_tts_response(request: Request, user_text: str, history: list, is_raw_prompt: bool = False, save_user_msg: Optional[str] = None, fallback_text: str = "Хм, я так задумалась, что прослушала. Повтори ещё раз?") -> StreamingResponse:
    """Генерирует NDJSON-поток: сначала мета-эмоция, затем по одному WAV-чанку на предложение."""
    async def event_generator():
        global conversation_history, request_counter
        t_start = time.perf_counter()
        loop = asyncio.get_running_loop()
        out_q: queue.Queue = queue.Queue()
        result_holder: dict = {}
        cancel_event = threading.Event()

        try:
            async with ollama_lock:
                prod_thread = threading.Thread(
                    target=_ollama_stream_producer,
                    args=(user_text, history, is_raw_prompt, out_q, result_holder, cancel_event),
                    daemon=True
                )
                prod_thread.start()

                sent_any_audio = False
                def _get_q():
                    try:
                        return out_q.get(timeout=0.3)
                    except queue.Empty:
                        return ("ping", None)

                while True:
                    if await request.is_disconnected():
                        cancel_event.set()
                        break
                    kind, payload = await loop.run_in_executor(None, _get_q)
                    if kind == "ping":
                        continue
                    if kind == "meta":
                        yield json.dumps({"type": "meta", "emotion": payload}, ensure_ascii=False) + "\n"
                    elif kind == "sentence":
                        if await request.is_disconnected():
                            cancel_event.set()
                            break
                        async with tts_lock:
                            wav_bytes = await loop.run_in_executor(None, _synthesize_sentence_wav, payload)
                        if wav_bytes:
                            if not sent_any_audio:
                                ttfa = time.perf_counter() - t_start
                                print(f"⚡ Первый звук готов за {ttfa:.2f} сек")
                            sent_any_audio = True
                            b64 = base64.b64encode(wav_bytes).decode("ascii")
                            yield json.dumps({"type": "audio", "subtitle": payload, "audio_b64": b64}, ensure_ascii=False) + "\n"
                    elif kind == "done":
                        break

                prod_thread.join(timeout=2.0)

            if not sent_any_audio and not cancel_event.is_set():
                result_holder["emotion"] = "разговор"
                result_holder["text"] = fallback_text
                yield json.dumps({"type": "meta", "emotion": "talk"}, ensure_ascii=False) + "\n"
                async with tts_lock:
                    wav_bytes = await loop.run_in_executor(None, _synthesize_sentence_wav, fallback_text)
                if wav_bytes:
                    b64 = base64.b64encode(wav_bytes).decode("ascii")
                    yield json.dumps({"type": "audio", "subtitle": fallback_text, "audio_b64": b64}, ensure_ascii=False) + "\n"

            final_emotion = result_holder.get("emotion", "разговор")
            final_text = result_holder.get("text", "")
            if final_text:
                tag = " (прервано)" if cancel_event.is_set() else ""
                print(f"🦊 Калина{tag} [{final_emotion}]: {final_text}")
                async with history_lock:
                    if save_user_msg:
                        conversation_history.append({"role": "user", "content": save_user_msg})
                    conversation_history.append({"role": "assistant", "content": f"[{final_emotion}] {final_text}"})
                    if len(conversation_history) > MAX_HISTORY:
                        conversation_history = conversation_history[-MAX_HISTORY:]
        finally:
            cancel_event.set()
            request_counter += 1
            if request_counter % 25 == 0:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    return StreamingResponse(event_generator(), media_type="application/x-ndjson")

@app.post("/process")
async def process_audio(request: Request, audio: UploadFile = File(...)):
    global conversation_history
    
    try:
        audio_bytes = await audio.read()
        # Отсекаем совсем короткие шумы/клики (< 0.5 сек при 16kHz 16bit mono = ~16 КБ)
        if len(audio_bytes) < 16000:
            raise HTTPException(status_code=400, detail="Слишком короткий звук")

        audio_stream = io.BytesIO(audio_bytes)
        loop = asyncio.get_running_loop()
        t_asr = time.perf_counter()
        segs, _ = await loop.run_in_executor(
            None,
            lambda: ASR.transcribe(
                audio_stream,
                language="ru",
                vad_filter=True,
                condition_on_previous_text=False,
                no_speech_threshold=0.7,
                log_prob_threshold=-0.8,
                initial_prompt="Стример, Кхарн, Калина, ВоВ, Кхорн, данж, босс, лут, мобы, рейд, клерик, паладин, друид."
            )
        )
        asr_sec = time.perf_counter() - t_asr
        user_text = " ".join(x.text for x in segs).strip()  
        hallucinations = [
            "редактор субтитров", "корректор", "субтитры",
            "продолжение следует", "спасибо за просмотр",
            "подписывайтесь на канал", "синецкая", "егорова", "семкин"
        ]
        if user_text.lower().count("лут") >= 2 or "клерик, паладин" in user_text.lower() or "стример, кхарн" in user_text.lower():
            raise HTTPException(status_code=400, detail="Галлюцинация Whisper (initial_prompt)")
        if any(bad in user_text.lower() for bad in hallucinations):
            raise HTTPException(status_code=400, detail="Галлюцинация Whisper (титры)")
        if not user_text:
            raise HTTPException(status_code=400, detail="Речь не распознана")

        # --- СБРОС ПАМЯТИ ПО ГОЛОСОВОЙ КОМАНДЕ ---
        clean_cmd = re.sub(r'[^\w\s]', '', user_text.lower())  # убираем запятые и точки для точного совпадения
        reset_phrases = ["калина забудь", "забудь всё", "сброс памяти", "очисти память", "очистить память", "удали память", "удалить память", "новая тема"]
        if any(phrase in clean_cmd for phrase in reset_phrases):
            async with history_lock:
                conversation_history.clear()
            print("🧹 [MEMORY] Память Калины очищена по голосовой команде!")
            kalina_resp = KalinaResponse(
                emotion="удивление",
                text="Постой, а о чём это мы только что говорили? У меня всё из головы вылетело! Начинаем с чистого листа, Кхарн!"
            )
            return await generate_tts_response(kalina_resp)
            
        print(f"🎙️ Стример ({asr_sec:.2f}с): {user_text}")
        if not is_safe_for_stream(user_text):
            kalina_resp = KalinaResponse(
                emotion="удивление",
                text=random.choice(SAFE_DEFLECTS)
            )
            return await generate_tts_response(kalina_resp)

        # Отправляем ИМЕННО речь Стримера
        async with history_lock:
            history_snapshot = list(conversation_history)

        return await stream_tts_response(
            request,
            user_text=user_text,
            history=history_snapshot,
            is_raw_prompt=False,
            save_user_msg=f"Кхарн: {user_text}",
            fallback_text="Хм, я так задумалась о нашей тактике, что прослушала. Повтори ещё раз?"
        )
        
    except HTTPException:
        raise
    except Exception:
        print(f"[SERVER ERROR] {traceback.format_exc()}")
        raise HTTPException(status_code=500, detail="Внутренняя ошибка сервера")

@app.post("/initiative")
async def trigger_initiative(request: Request):
    global conversation_history
    
    prompts = [
        "СИСТЕМА: Кхарн занят боем или молчит. Коротко подколи его (1–2 предложения) или прокомментируй обстановку в игре.",
        "СИСТЕМА: Пауза в эфире. Выдвини короткую абсурдную бытовую теорию про монстров, боссов или лут в этой локации (2–3 предложения).",
        "СИСТЕМА: Пауза в эфире. Вспомни забавный случай про Миззла, Крапинку и Долли или бабушку-пиратку в контексте текущей игры (2–3 предложения).",
        "СИСТЕМА: Пауза в эфире. Спроси у Кхарна или зрителей в чате их мнение о происходящем, с юмором прикрываясь спиной напарника (1–2 предложения).",
    ]
    trigger_text = random.choice(prompts)

    try:
        if ollama_lock.locked():
            raise HTTPException(status_code=429, detail="Модель сейчас занята")
        async with history_lock:
            history_snapshot = list(conversation_history)

        return await stream_tts_response(
            request,
            user_text=trigger_text,
            history=history_snapshot,
            is_raw_prompt=True,
            save_user_msg="[Пауза в эфире]",
            fallback_text="Кхарн, ты там не уснул в своей броне? Враги сами себя не порубят!"
        )
    except HTTPException:
        raise
    except Exception:
        print(f"[INITIATIVE ERROR] {traceback.format_exc()}")
        raise HTTPException(status_code=500, detail="Ошибка сервера при инициативе")

class ChatRequest(BaseModel):
    username: str
    message: str

@app.post("/chat")
async def process_chat(request: Request, req: ChatRequest):
    global conversation_history
    loop = asyncio.get_running_loop()

    # --- ФИКС: проверка на пустой ник ---
    if not req.username or not req.message:
        raise HTTPException(status_code=400, detail="Пустой ник или сообщение")
    # ------------------------------------

    safe_nick = transliterate_nick(req.username)
    if not is_safe_for_stream(req.message):
        kalina_resp = KalinaResponse(
            emotion="злость",
            text=random.choice(SAFE_DEFLECTS)
        )
        return await generate_tts_response(kalina_resp)

    user_prompt = f"[Зритель {safe_nick}]: {req.message}"

    print(f"💬 Чат ({req.username}): {req.message}")

    try:
        async with history_lock:
            history_snapshot = list(conversation_history)

        return await stream_tts_response(
            request,
            user_text=user_prompt,
            history=history_snapshot,
            is_raw_prompt=True,
            save_user_msg=user_prompt,
            fallback_text=f"Слушай, {safe_nick}, я так засмотрелась на блестяшку, что пропустила твой вопрос! Повтори ещё раз!"
        )
    except HTTPException:
        raise
    except Exception:
        print(f"[CHAT ERROR] {traceback.format_exc()}") # <--- Уже есть, но он не выводится в консоль
        raise HTTPException(status_code=500, detail="Внутренняя ошибка сервера при ответе чату")

if __name__ == '__main__':
    print("\n[READY] Сервер запущен на 0.0.0.0:8000")
    uvicorn.run(app, host="0.0.0.0", port=8000)
