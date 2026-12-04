import asyncio
import json
import os
import random
import re
import shutil
import sqlite3
import time
import unicodedata
from datetime import datetime, timedelta, timezone
import urllib.error
import urllib.request
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from build_hyper_db import build_database

IS_VERCEL = bool(os.getenv("VERCEL"))
BASE_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = BASE_DIR / "templates"

app = FastAPI(title="Asker — Assistente Acadêmico")
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

DB_PATH = Path("/tmp/asker.db") if IS_VERCEL else (BASE_DIR / "asker.db")
SEED_DB_PATH = BASE_DIR / "asker.db"

VERCEL_AI_URL = (
    os.getenv("VERCEL_AI_URL")
    or os.getenv("VERCEL_API_URL")
    or os.getenv("AI_GATEWAY_URL")
    or ""
).strip()
VERCEL_AI_KEY = (
    os.getenv("VERCEL_AI_KEY")
    or os.getenv("VERCEL_API_KEY")
    or os.getenv("AI_GATEWAY_API_KEY")
    or os.getenv("OPENAI_API_KEY")
    or ""
).strip()
MODEL_NAME = (
    os.getenv("VERCEL_AI_MODEL")
    or os.getenv("AI_MODEL")
    or "openai/gpt-4o-mini"
).strip()
REQUEST_TIMEOUT_SECONDS = 25.0
_db_initialized = False

AgentId = Literal[
    "agent_1_generalista",
    "agent_2_financeiro",
    "agent_3_vida_academica",
    "agent_4_secretario",
    "agent_5_suporte_tecnologico",
    "agent_6_ingresso_comercial",
    "agent_7_servico_ao_aluno",
]


class RouteDecision(BaseModel):
    target_agent: AgentId
    topic: str
    sentiment: Literal["positivo", "neutro", "negativo", "urgente"]
    needs_human: bool = False
    direct_reply: str | None = None


class ChatRequest(BaseModel):
    message: str
    session_id: str = "default"
    current_agent: AgentId = "agent_1_generalista"


sessions_history: dict[str, list[str]] = {}
pending_lookup: dict[str, str] = {}
pending_due_day: set[str] = set()
active_menu: dict[str, str] = {}
session_students: dict[str, dict] = {}
last_topic_by_session: dict[str, str] = {}
last_greeting_index: dict[str, int] = {}
last_followup_index: dict[str, int] = {}
last_option_followup_index: dict[str, int] = {}

LOCK_ENROLLMENT_REPLY = (
    "Irei fazer o pré cancelamento, mas por questões burocráticas solicito "
    "sua presença na universidade para confirmar e assinar o encerramento da sua matricula"
)

CHANGE_SHIFT_REPLY = (
    "Atualmente você está no turno noturno, entretanto para trocar de turno "
    "você deve entrar em contato com seu coordenador, ele irá dizer se é possível ou não."
)

STAGE_NOT_ELIGIBLE_REPLY = "No momento você não está apto para fazer o estágio."

STAGE_ELIGIBLE_REPLY = (
    "Verifiquei e você já pode estagiar, confira com seu coordenador as ofertas disponiveis"
)

LIBRARY_REFORM_REPLY = (
    "A biblioteca física está em reforma no momento, mas você pode acessar a biblioteca online normalmente! 📚💻"
)

PAYMENT_CHANNEL_REPLY = (
    "Você deve acessar a parte financeira do aplicativo da sua instituição, lá você verá as opções de pagamentos."
)

INVALID_DUE_DAY_REPLY = "Calma, o mês só tem 31 dias repita novamente."

NOT_UNDERSTOOD_REPLY = (
    "Ops, não entendi muito bem o que você quis dizer 😅. Pode ser um pouco mais claro?\n\n"
    "Aqui vão algumas sugestões do que você pode me perguntar:\n"
    "- *\"Qual aula vou ter hoje?\"* (quadro de aulas)\n"
    "- *\"Qual o meu progresso no curso?\"*\n"
    "- *\"Quero ver minhas notas e faltas\"*\n"
    "- *\"Quero mudar a data de vencimento da mensalidade\"*\n"
    "- *\"Quero mudar de turno\"*\n"
    "- *\"Como faço para pedir carteirinha de estudante?\"*\n"
    "- *\"Quero falar com um humano\"*"
)

HUMAN_HANDOFF_MENU_REPLY = (
    "okay, estou abrindo um chamado, selecione o assunto abaixo\n"
    "1 - Atendimento Geral / Boas-vindas\n"
    "2 - Financeiro (boletos, vencimentos, bolsa, rematrícula)\n"
    "3 - Vida Acadêmica (notas, faltas, progresso, trancamento)\n"
    "4 - Secretaria (declarações, atestados, diplomas, carteirinha)\n"
    "5 - Suporte Tecnológico (AVA, login, senha, aplicativo)\n"
    "6 - Ingresso / Comercial (ENEM, bolsas, matrícula)\n"
    "7 - Serviço ao Aluno (biblioteca, estágio, calendário, campus)\n\n"
    "Digite o número do assunto desejado."
)

HUMAN_HANDOFF_CONFIRMED_REPLY = (
    "Certinho, em breve alguém entrará na conversa, foi um prazer te ajudar"
)

HUMAN_AGENT_OPTIONS: dict[str, tuple[AgentId, str]] = {
    "1": ("agent_1_generalista", "chamado-humano-generalista"),
    "2": ("agent_2_financeiro", "chamado-humano-financeiro"),
    "3": ("agent_3_vida_academica", "chamado-humano-vida-academica"),
    "4": ("agent_4_secretario", "chamado-humano-secretaria"),
    "5": ("agent_5_suporte_tecnologico", "chamado-humano-suporte"),
    "6": ("agent_6_ingresso_comercial", "chamado-humano-ingresso"),
    "7": ("agent_7_servico_ao_aluno", "chamado-humano-servico-aluno"),
}

CARD_MENUS: dict[str, tuple[AgentId, str, str]] = {
    "financeiro": (
        "agent_2_financeiro",
        "menu-financeiro",
        "Sobre o setor **Financeiro**, o que exatamente você deseja consultar?\n"
        "1 - Situação da mensalidade, valor e dia de vencimento\n"
        "2 - Consultar benefício / bolsa ativa\n"
        "3 - Parcelamento de rematrícula\n"
        "4 - Segunda via de boleto e comprovantes\n\n"
        "Digite o número da opção desejada.",
    ),
    "vida_academica": (
        "agent_3_vida_academica",
        "menu-vida-academica",
        "Sobre **Vida Acadêmica**, o que exatamente você deseja ver?\n"
        "1 - Notas e aproveitamento geral\n"
        "2 - Frequência e faltas por disciplina\n"
        "3 - Calendário acadêmico\n"
        "4 - Trancar ou cancelar matrícula\n\n"
        "Digite o número da opção desejada.",
    ),
    "servicos_estagio": (
        "agent_7_servico_ao_aluno",
        "menu-servicos-estagio",
        "Sobre **Serviços e Estágio**, o que você precisa?\n"
        "1 - Situação e disponibilidade de estágio\n"
        "2 - Biblioteca física e acesso online\n"
        "3 - Declarações, atestados e documentos\n\n"
        "Digite o número da opção desejada.",
    ),
    "calendario": (
        "agent_7_servico_ao_aluno",
        "calendario-opcoes",
        "Calendário acadêmico — escolha uma opção:\n"
        "1 - Ver o fim das aulas\n"
        "2 - Ver a programação do mês de dezembro\n"
        "3 - Ver previsão de conclusão\n\n"
        "Digite 1, 2 ou 3.",
    ),
    "atendimento_humano": (
        "agent_1_generalista",
        "menu-atendimento-humano",
        HUMAN_HANDOFF_MENU_REPLY,
    ),
}

FOLLOWUP_VARIATIONS: list[str] = [
    "Posso ajudar com mais alguma coisa? 😊",
    "Tem mais alguma dúvida em que eu possa te ajudar? ✨",
    "Quer ver mais alguma coisa por aqui? 👍",
    "Posso te ajudar com mais algum assunto agora? 😄",
]

OPTION_FOLLOWUP_VARIATIONS: list[str] = [
    "Quer falar sobre mais uma opção? É só digitar o número! 🔢",
    "Deseja ver mais uma opção desse menu? Basta mandar o número novamente! 😊",
    "Quer falar sobre mais uma opção? Pode digitar o número aqui embaixo! 👇",
]

GREETING_KEYWORDS = {
    "oi", "oii", "oiii", "ola", "olá", "tudo bem", "tudo bom", "td bem", "td bom",
    "como vai", "como vc ta", "como voce ta", "como esta", "como esta voce",
    "bom dia", "boa tarde", "boa noite", "opa", "e ai", "e aí", "eae", "EAE",
    "E ai", "Eae man", "fala ai", "fala aí", "salve", "alo", "alô", "hey", "hi",
}

GREETING_VARIATIONS: list[str] = [
    "Olá! Eu sou o Asker, pode me chamar de Ask, que é 'pergunta' em inglês haha 😆😅😔👍. Enfim, como posso te ajudar hoje?",
    "E aí, tudo certo por aí? Sou o Asker (ou Ask, pros mais intimos 😄). Me diz o que você precisa ver hoje: notas, faltas, quadro de aulas, mensalidade ou outra dúvida?",
    "Olá! Seja muito bem-vindo ao atendimento do Asker. Como posso auxiliar você hoje?",
    "Opa, tudo bem? Prometo responder mais rápido que fila de secretaria 😅. Qual é a sua dúvida de hoje?",
    "Bom dia/boa tarde/boa noite! Sou o Asker, assistente acadêmico. Em que posso ser útil para você agora?",
    "Oi! Pode chamar de Ask — afinal, o meu trabalho é justamente resolver pergunta atrás de pergunta 😉. O que manda hoje?",
    "Saudações! Sou o Asker, assistente acadêmico. Como posso ajudar você hoje?",
    "Aoba! Sou o Asker, assistente acadêmico. Qual é a sua dúvida hoje? Posso ajudar com notas, faltas, quadro de aulas, mensalidade ou outra coisa.",
    "Hey! Sou o Asker, assistente acadêmico. Qual é a sua dúvida hoje? Posso ajudar com notas, faltas, quadro de aulas, mensalidade ou outra coisa.",
    "Fala comigo bebê! Sou o Asker, assistente acadêmico. Qual é a sua dúvida hoje? Posso ajudar com notas, faltas, quadro de aulas, mensalidade ou outra coisa.",
]

SPECIALIST_PROMPTS: dict[AgentId, tuple[str, str]] = {
    "agent_1_generalista": (
        "Asker · Agente 1 (Boas-vindas)",
        "Você é o Agente 1 (Boas-vindas) do Asker. Responda em português de forma curta, acolhedora e clara.",
    ),
    "agent_2_financeiro": (
        "Asker · Agente 2 (Financeiro)",
        "Você é o Agente 2 (Financeiro) do Asker. Auxilie de forma objetiva sobre finanças acadêmicas, boletos, vencimentos, descontos, rematrícula e comprovantes.",
    ),
    "agent_3_vida_academica": (
        "Asker · Agente 3 (Vida Acadêmica)",
        "Você é o Agente 3 (Vida Acadêmica) do Asker. Auxilie sobre notas, frequência, quadro de aulas, histórico, aproveitamento, progresso no curso, calendário, trancamento e formatura.",
    ),
    "agent_4_secretario": (
        "Asker · Agente 4 (Secretário)",
        "Você é o Agente 4 (Secretário) do Asker. Auxilie sobre declarações, atestados, diplomas, carteirinha estudantil, documentos e protocolos.",
    ),
    "agent_5_suporte_tecnologico": (
        "Asker · Agente 5 (Suporte Tecnológico)",
        "Você é o Agente 5 (Suporte Tecnológico) do Asker. Auxilie sobre login, senha, AVA, aplicativos e acesso.",
    ),
    "agent_6_ingresso_comercial": (
        "Asker · Agente 6 (Ingresso / Comercial)",
        "Você é o Agente 6 (Ingresso / Comercial) do Asker. Auxilie sobre ENEM, bolsas, processo seletivo, cursos e matrícula.",
    ),
    "agent_7_servico_ao_aluno": (
        "Asker · Agente 7 (Serviço ao Aluno)",
        "Você é o Agente 7 (Serviço ao Aluno) do Asker. Auxilie sobre biblioteca, estágios, atividades complementares, calendário e campus.",
    ),
}

STUDENTS_SEED: list[dict] = [
    {
        "ra": "12345678910",
        "cpf": "12365478900",
        "name": "Thomas Carvalho Duval",
        "course": "Direito",
        "semester": 2,
        "completed_pct": 20,
        "remaining_pct": 80,
        "graduation_forecast": "2030",
        "performance_pct": 79,
        "scholarship_info": "Bolsa de 58% pelo ENEM",
        "tuition_amount": "R$ 965,78",
        "tuition_due_day": 17,
    },
    {
        "ra": "98765432100",
        "cpf": "78945612311",
        "name": "Beatriz Andrade Lima",
        "course": "Enfermagem",
        "semester": 4,
        "completed_pct": 45,
        "remaining_pct": 55,
        "graduation_forecast": "2029",
        "performance_pct": 86,
        "scholarship_info": "Bolsa de 40% (ProUni / Mérito)",
        "tuition_amount": "R$ 1.120,40",
        "tuition_due_day": 10,
    },
]

CLASS_SCHEDULES_BY_RA: dict[str, list[tuple[str, str]]] = {
    "12345678910": [
        ("Segunda e Terça", "Direito Penal"),
        ("Quarta", "Direito Administrativo"),
        ("Quinta e Sexta", "Direito Civil"),
    ],
    "98765432100": [
        ("Segunda e Terça", "Biologia"),
        ("Quarta", "Simulação de Atendimento ao Adulto/Idoso"),
        ("Quinta", "Urgência / Estágio Crítico"),
        ("Sexta", "Prática no Laboratório"),
    ],
}

GRADES_ATTENDANCE_SEED: list[tuple[str, str, int, int, int]] = [
    ("12345678910", "Direito Civil", 30, 30, 5),
    ("12345678910", "Direito Constitucional", 15, 30, 7),
    ("12345678910", "Direito Penal", 25, 25, 11),
    ("98765432100", "Biologia", 28, 29, 3),
    ("98765432100", "Simulação de Atendimento ao Adulto/Idoso", 26, 27, 4),
    ("98765432100", "Urgência / Estágio Crítico", 24, 25, 6),
]

CALENDAR_SEED: list[tuple[str, str]] = [
    ("Direito", "Semana de apresentação da A3: de 3 a 15 de dezembro. Anote essa data para não perder o prazo!"),
    ("Enfermagem", "Avaliações práticas de laboratório e estágio crítico de Enfermagem: de 4 a 14 de dezembro. Fique atenta aos prazos!"),
]


def _get_conn() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(DB_PATH)


def normalize_text(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.lower())
    without_accents = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return " ".join(without_accents.split())


# Horário de Brasília (o Brasil não tem horário de verão desde 2019).
BRASILIA_TZ = timezone(timedelta(hours=-3))
DIAS_SEMANA = ["segunda-feira", "terça-feira", "quarta-feira", "quinta-feira", "sexta-feira", "sábado", "domingo"]
MESES = ["janeiro", "fevereiro", "março", "abril", "maio", "junho", "julho",
         "agosto", "setembro", "outubro", "novembro", "dezembro"]

# Perguntas cuja resposta muda com o tempo: não devem ser memorizadas.
TIME_SENSITIVE_RE = re.compile(
    r"\b(hoje|amanha|ontem|agora|horas?|horario atual|que dia|data atual|dia da semana|"
    r"esta semana|essa semana|semana que vem|este mes|esse mes|mes que vem|este ano|esse ano)\b"
)


def current_date_text() -> str:
    agora = datetime.now(BRASILIA_TZ)
    return (
        f"{DIAS_SEMANA[agora.weekday()]}, {agora.day} de {MESES[agora.month - 1]} "
        f"de {agora.year}, {agora.strftime('%H:%M')} (horário de Brasília)"
    )


def should_learn(message: str) -> bool:
    norm = normalize_text(message)
    if TIME_SENSITIVE_RE.search(norm):
        return False
    # Sequências de 5+ dígitos costumam ser CPF, RA ou outros dados pessoais.
    if re.search(r"\d{5,}", re.sub(r"[.\-/\s]", "", message)):
        return False
    return True


def only_digits(text: str) -> str:
    return re.sub(r"\D", "", text)


def extract_question_variants(message: str) -> list[str]:
    norm = normalize_text(message).strip(" ?!.,")
    if not norm:
        return []
    variants = {norm}
    stripped = re.sub(
        r"^(?:oi|ola|ei|por favor|pfv|me diz|me diga|fala|fala ai|quero saber|queria saber|sabe dizer|pode me dizer|pode dizer|como e que|qual e)\s+",
        "",
        norm,
    ).strip(" ?!.,")
    if len(stripped) >= 4:
        variants.add(stripped)
    return list(variants)


def _pick_non_repeating(options: list[str], store: dict[str, int], key: str) -> str:
    total = len(options)
    prev_idx = store.get(key)
    candidates = [i for i in range(total) if i != prev_idx]
    chosen_idx = random.choice(candidates if candidates else list(range(total)))
    store[key] = chosen_idx
    return options[chosen_idx]


def pick_greeting_reply(session_id: str) -> str:
    return _pick_non_repeating(GREETING_VARIATIONS, last_greeting_index, session_id)


def attach_followup(reply: str, session_id: str, mode: str = "general") -> str:
    if mode == "none":
        return reply.rstrip()
    if mode == "option":
        suffix = _pick_non_repeating(OPTION_FOLLOWUP_VARIATIONS, last_option_followup_index, session_id)
    else:
        suffix = _pick_non_repeating(FOLLOWUP_VARIATIONS, last_followup_index, session_id)
    return f"{reply.rstrip()}\n\n{suffix}"


def _record_response(
    session_id: str,
    history: list[str],
    chosen_agent: AgentId,
    topic: str,
    reply: str,
    sentiment: str = "neutro",
    needs_human: bool = False,
) -> dict:
    last_topic_by_session[session_id] = topic
    agent_label, _ = SPECIALIST_PROMPTS[chosen_agent]
    history.append(f"{agent_label}: {reply}")
    return {
        "reply": reply,
        "agent": agent_label,
        "agent_id": chosen_agent,
        "topic": topic,
        "sentiment": sentiment,
        "needs_human": needs_human,
    }


def get_stage_reply(known_student: dict | None) -> tuple[str, str]:
    st = (known_student or {}).get("student") or {}
    ra = str(st.get("ra") or "")
    name = normalize_text(str(st.get("name") or ""))
    if ra == "98765432100" or "beatriz andrade lima" in name:
        return ("estagio-apto", STAGE_ELIGIBLE_REPLY)
    return ("estagio-inapto", STAGE_NOT_ELIGIBLE_REPLY)


def is_greeting_message(message: str) -> bool:
    norm = normalize_text(message).rstrip("!?., ")
    return norm in GREETING_KEYWORDS


def is_change_shift_request(message: str) -> bool:
    norm = normalize_text(message)
    return any(
        k in norm
        for k in [
            "mudar de turno", "mudar o turno", "trocar de turno", "trocar o turno",
            "alterar turno", "mudar turno", "trocar turno",
        ]
    )


def is_change_due_day_request(message: str) -> bool:
    norm = normalize_text(message)
    has_change_verb = any(
        v in norm
        for v in ["mudar", "alterar", "trocar", "escolher", "definir", "ajustar", "modificar"]
    )
    has_due_target = any(
        t in norm
        for t in [
            "vencimento", "data de vencimento", "dia de vencimento", "dia do vencimento",
            "data do vencimento", "vencimento da mensalidade", "data da mensalidade", "dia da mensalidade",
        ]
    )
    return has_change_verb and has_due_target


def parse_due_day_input(message: str) -> int | None:
    match = re.fullmatch(r"\s*(?:dia\s*)?(-?\d+)\s*", normalize_text(message))
    if not match:
        return None
    return int(match.group(1))


def update_student_due_day(ra: str, new_day: int) -> None:
    with _get_conn() as conn:
        conn.execute("UPDATE students SET tuition_due_day = ? WHERE ra = ?", (new_day, ra))
        conn.commit()


def is_human_handoff_request(message: str) -> bool:
    norm = normalize_text(message).rstrip("!?., ")
    return any(
        k in norm
        for k in [
            "quero falar com um humano", "falar com um humano", "falar com humano",
            "atendimento humano", "falar com atendente", "falar com um atendente",
            "quero um atendente", "falar com uma pessoa", "falar com alguem",
            "abrir chamado", "abrir um chamado", "suporte humano",
        ]
    )


def parse_human_subject_choice(message: str) -> str | None:
    digit = parse_menu_digit(message)
    if digit in HUMAN_AGENT_OPTIONS:
        return digit
    norm = normalize_text(message).strip()
    if any(k in norm for k in ["geral", "boas vindas", "boas-vindas"]):
        return "1"
    if "financeiro" in norm:
        return "2"
    if any(k in norm for k in ["vida academica", "academica", "notas", "faltas"]):
        return "3"
    if any(k in norm for k in ["secretaria", "secretario", "documentos", "carteirinha"]):
        return "4"
    if any(k in norm for k in ["suporte", "tecnologico", "ava", "sistema"]):
        return "5"
    if any(k in norm for k in ["ingresso", "comercial", "enem", "bolsa"]):
        return "6"
    if any(k in norm for k in ["servico", "estagio", "biblioteca", "calendario"]):
        return "7"
    return None


def detect_card_menu_trigger(message: str) -> str | None:
    norm = normalize_text(message).strip()
    if norm in {
        "menu_financeiro",
        "quero verificar minha situacao financeira, vencimento de fatura ou comprovantes",
    }:
        return "financeiro"
    if norm in {
        "menu_vida_academica",
        "quero ver meu historico escolar, notas e frequencia ou trancar matricula",
    }:
        return "vida_academica"
    if norm in {
        "menu_servicos_estagio",
        "preciso de ajuda com estagio, validacao, biblioteca ou documentos",
    }:
        return "servicos_estagio"
    return None


def parse_menu_digit(message: str) -> str | None:
    norm = normalize_text(message).strip()
    match = re.fullmatch(r"(?:opcao\s*)?([1-9])", norm)
    return match.group(1) if match else None


def is_lock_enrollment_request(message: str) -> bool:
    norm = normalize_text(message)
    return any(
        k in norm
        for k in [
            "trancar matricula", "trancar a matricula", "trancar minha matricula", "trancar",
            "cancelar matricula", "cancelar a matricula", "cancelar minha matricula",
            "encerrar matricula", "encerrar a matricula", "encerrar minha matricula",
            "desistir do curso",
        ]
    )


def is_stage_request(message: str) -> bool:
    norm = normalize_text(message)
    return any(
        k in norm
        for k in [
            "estagiar", "quero estagiar", "posso estagiar", "da pra estagiar",
            "estagio", "estagios", "fazer estagio", "vaga de estagio",
        ]
    )


def is_library_request(message: str) -> bool:
    norm = normalize_text(message)
    return any(
        k in norm
        for k in [
            "biblioteca", "acervo", "pegar livro", "emprestimo de livro",
            "livro da biblioteca", "tem livro", "alugar livro",
        ]
    )


def is_calendar_menu_request(message: str) -> bool:
    norm = normalize_text(message)
    return any(
        k in norm
        for k in ["calendario academico", "calendario", "consultar calendario", "ver calendario"]
    )


def resolve_contextual_followup(message: str, session_id: str) -> tuple[AgentId, str, str] | None:
    prev_topic = last_topic_by_session.get(session_id)
    if not prev_topic:
        return None
    norm = normalize_text(message).rstrip("!?., ")
    asks_how_or_where = any(
        k in norm
        for k in [
            "como pago", "onde pago", "como pagar", "onde pagar",
            "qual opcao de pagamento", "quais opcoes de pagamento",
            "como faco para pagar", "como eu pago", "onde eu pago",
            "como funciona o pagamento", "onde vejo isso", "onde olho isso",
            "como faco isso", "onde faco isso",
        ]
    )
    if asks_how_or_where and prev_topic in {
        "parcelamento-rematricula", "mensalidade-aluno", "bolsa-aluno",
        "segunda-via-boleto", "formas-pagamento-pix-cartao", "negociacao-dividas-acordo",
        "comprovante-imposto-renda", "menu-financeiro",
    }:
        return ("agent_2_financeiro", "como-onde-pagar", PAYMENT_CHANNEL_REPLY)
    return None


def ensure_learning_tables(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS learned_questions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            agent_id TEXT NOT NULL,
            topic TEXT NOT NULL,
            question_raw TEXT NOT NULL,
            question_norm TEXT NOT NULL UNIQUE,
            answer TEXT NOT NULL,
            hits INTEGER NOT NULL DEFAULT 1,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
    )


def learn_from_interaction(message: str, agent_id: AgentId, topic: str, answer: str) -> None:
    if not should_learn(message):
        return
    variants = extract_question_variants(message)
    clean_ans = (answer or "").strip()
    if not variants or not clean_ans:
        return
    if topic in {
        "atendimento-geral", "boas-vindas-humor", "estagio-inapto",
        "estagio-apto", "trancamento-matricula", "biblioteca-reforma", "nao-entendido",
    }:
        return
    try:
        with _get_conn() as conn:
            conn.row_factory = sqlite3.Row
            ensure_learning_tables(conn)
            for v in variants:
                existing_learned = conn.execute(
                    "SELECT id FROM learned_questions WHERE question_norm = ?", (v,)
                ).fetchone()
                if existing_learned:
                    conn.execute(
                        """
                        UPDATE learned_questions
                        SET hits = hits + 1, answer = ?, updated_at = CURRENT_TIMESTAMP
                        WHERE id = ?
                        """,
                        (clean_ans, existing_learned["id"]),
                    )
                else:
                    conn.execute(
                        """
                        INSERT INTO learned_questions (
                            agent_id, topic, question_raw, question_norm, answer, hits
                        ) VALUES (?, ?, ?, ?, ?, 1)
                        """,
                        (agent_id, topic, message.strip(), v, clean_ans),
                    )
            conn.commit()
    except sqlite3.Error as exc:
        print(f"AVISO SQLITE LEARN: {exc}")


def init_db(force: bool = False) -> None:
    global _db_initialized
    if _db_initialized and not force:
        return

    if IS_VERCEL and SEED_DB_PATH.exists() and not DB_PATH.exists():
        DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(SEED_DB_PATH, DB_PATH)

    with _get_conn() as conn:
        ensure_learning_tables(conn)
        has_kb = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='knowledge_base'"
        ).fetchone()
        kb_count = (
            conn.execute("SELECT COUNT(*) FROM knowledge_base").fetchone()[0]
            if has_kb
            else 0
        )

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS students (
                ra TEXT PRIMARY KEY,
                cpf TEXT NOT NULL UNIQUE,
                name TEXT NOT NULL,
                course TEXT NOT NULL,
                semester INTEGER NOT NULL,
                completed_pct INTEGER NOT NULL,
                remaining_pct INTEGER NOT NULL,
                graduation_forecast TEXT NOT NULL,
                performance_pct INTEGER NOT NULL,
                scholarship_info TEXT NOT NULL,
                tuition_amount TEXT NOT NULL,
                tuition_due_day INTEGER NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS student_grades_attendance (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ra TEXT NOT NULL,
                subject TEXT NOT NULL,
                a1 INTEGER NOT NULL,
                a2 INTEGER NOT NULL,
                absences INTEGER NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS course_calendars (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                course TEXT NOT NULL,
                event_info TEXT NOT NULL
            )
            """
        )

        for st in STUDENTS_SEED:
            existing_student = conn.execute(
                "SELECT tuition_due_day FROM students WHERE ra = ?", (st["ra"],)
            ).fetchone()
            due_day_to_use = existing_student[0] if existing_student else st["tuition_due_day"]
            conn.execute(
                """
                INSERT OR REPLACE INTO students (
                    ra, cpf, name, course, semester, completed_pct, remaining_pct,
                    graduation_forecast, performance_pct, scholarship_info,
                    tuition_amount, tuition_due_day
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    st["ra"], st["cpf"], st["name"], st["course"], st["semester"],
                    st["completed_pct"], st["remaining_pct"], st["graduation_forecast"],
                    st["performance_pct"], st["scholarship_info"], st["tuition_amount"],
                    due_day_to_use,
                ),
            )
            conn.execute("DELETE FROM student_grades_attendance WHERE ra = ?", (st["ra"],))

        conn.executemany(
            """
            INSERT INTO student_grades_attendance (ra, subject, a1, a2, absences)
            VALUES (?, ?, ?, ?, ?)
            """,
            GRADES_ATTENDANCE_SEED,
        )

        conn.execute("DELETE FROM course_calendars")
        conn.executemany(
            "INSERT INTO course_calendars (course, event_info) VALUES (?, ?)",
            CALENDAR_SEED,
        )
        conn.commit()

    if kb_count < 5000:
        try:
            build_database(DB_PATH)
        except TypeError:
            build_database()

    _db_initialized = True


def detect_lookup_intent(message: str) -> str | None:
    norm = normalize_text(message)
    if any(
        k in norm
        for k in [
            "qual aula", "quais aulas", "aula hoje", "aula hj", "aulas hoje", "aulas hj",
            "aula vou ter", "aulas vou ter", "aula tenho", "aula de hoje", "aulas tenho",
            "quadro de aulas", "quadro de horario", "quadro de horarios", "grade horaria",
            "grade de aulas", "horario das aulas", "horario de aula", "horarios das aulas",
            "materia hoje", "materia hj", "materias da semana", "aulas da semana",
        ]
    ):
        return "quadro_aulas"
    if any(
        k in norm
        for k in [
            "progresso", "meu progresso", "progresso no curso", "progresso do curso",
            "andamento do curso", "quanto falta do curso", "quanto falta para formar",
            "quanto falta para me formar", "porcentagem do curso", "percentual concluido",
            "porcentagem feita", "conclusao do curso",
        ]
    ):
        return "progresso"
    if any(
        k in norm
        for k in [
            "minha nota", "minhas notas", "meu boletim", "meu aproveitamento",
            "como estao minhas notas", "qual minha nota", "ver notas", "consultar notas",
            "mostre minhas notas",
        ]
    ):
        return "notas"
    if any(
        k in norm
        for k in [
            "minha falta", "minhas faltas", "minha frequencia", "quantas faltas",
            "ver faltas", "consultar faltas",
        ]
    ):
        return "faltas"
    if any(
        k in norm
        for k in ["minha bolsa", "qual minha bolsa", "ver minha bolsa", "consultar bolsa"]
    ):
        return "bolsa"
    if any(
        k in norm
        for k in [
            "minha mensalidade", "valor da minha mensalidade", "vencimento da minha mensalidade",
            "quando vence minha mensalidade", "qual valor da mensalidade",
            "consultar mensalidade", "ver minha mensalidade",
        ]
    ):
        return "mensalidade"
    return None


def find_student_by_identifier(message: str) -> dict | None:
    digits = only_digits(message)
    if len(digits) < 6:
        return None
    with _get_conn() as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT * FROM students WHERE ra = ? OR cpf = ?", (digits, digits)
        ).fetchone()
        if not row:
            return None
        grades = conn.execute(
            "SELECT subject, a1, a2, absences FROM student_grades_attendance WHERE ra = ?",
            (row["ra"],),
        ).fetchall()
        calendars = conn.execute(
            "SELECT event_info FROM course_calendars WHERE course = ?", (row["course"],)
        ).fetchall()
    return {
        "student": dict(row),
        "grades": [dict(g) for g in grades],
        "calendar_events": [c["event_info"] for c in calendars],
    }


def format_student_response(intent: str, data: dict) -> tuple[AgentId, str, str]:
    st = data["student"]
    grades = data["grades"]

    if intent == "quadro_aulas":
        ra = str(st.get("ra") or "")
        schedule = CLASS_SCHEDULES_BY_RA.get(ra, [])
        linhas = [
            f"Aluno: **{st['name']}** ({st['course']} · {st['semester']}º semestre)",
            "Para esse semestre seu quadro de aulas é:",
        ]
        for day_label, subject_name in schedule:
            linhas.append(f"- **{day_label}:** {subject_name}")
        return ("agent_3_vida_academica", "quadro-aulas", "\n".join(linhas))

    if intent == "progresso":
        texto = (
            f"Aluno: **{st['name']}** ({st['course']} · {st['semester']}º semestre)\n"
            f"- Progresso concluído: **{st['completed_pct']}%**\n"
            f"- Restante do curso: **{st['remaining_pct']}%**\n"
            f"- Previsão de conclusão: **{st['graduation_forecast']}**"
        )
        return ("agent_3_vida_academica", "progresso-curso", texto)

    if intent == "notas":
        linhas = [
            f"Aluno: **{st['name']}** ({st['course']} · {st['semester']}º semestre)",
            f"Aproveitamento geral da matéria: **{st['performance_pct']}%**",
            "Notas por UC:",
        ]
        for g in grades:
            linhas.append(f"- **{g['subject']}**: A1 = {g['a1']} | A2 = {g['a2']}")
        return ("agent_3_vida_academica", "notas-aluno", "\n".join(linhas))

    if intent == "faltas":
        linhas = [
            f"Aluno: **{st['name']}** ({st['course']} · {st['semester']}º semestre)",
            "Faltas por UC:",
        ]
        for g in grades:
            linhas.append(f"- **{g['subject']}**: {g['absences']} falta(s)")
        return ("agent_3_vida_academica", "faltas-aluno", "\n".join(linhas))

    if intent == "bolsa":
        texto = (
            f"Aluno: **{st['name']}** ({st['course']})\n"
            f"- Benefício ativo: **{st['scholarship_info']}**\n"
            f"- Valor atual da mensalidade: **{st['tuition_amount']}**"
        )
        return ("agent_2_financeiro", "bolsa-aluno", texto)

    texto = (
        f"Aluno: **{st['name']}** ({st['course']})\n"
        f"- Valor da mensalidade: **{st['tuition_amount']}**\n"
        f"- Dia de vencimento: todo **dia {st['tuition_due_day']}**\n"
        f"- Benefício ativo: **{st['scholarship_info']}**"
    )
    return ("agent_2_financeiro", "mensalidade-aluno", texto)


def format_calendar_option_response(option: str, data: dict) -> tuple[AgentId, str, str]:
    st = data["student"]
    events = data["calendar_events"]

    if option == "1":
        texto = (
            f"Curso: **{st['course']}** ({st['semester']}º semestre)\n"
            "Fim das aulas: **15 de dezembro** (conforme encerramento das atividades letivas e apresentações finais)."
        )
        return ("agent_7_servico_ao_aluno", "calendario-fim-aulas", texto)

    if option == "2":
        eventos_txt = "\n".join(f"- {ev}" for ev in events) if events else "- Sem eventos cadastrados para dezembro."
        texto = (
            f"Programação do mês de dezembro — **{st['course']}**:\n"
            f"{eventos_txt}\n"
            "- Encerramento das aulas: **15 de dezembro**."
        )
        return ("agent_7_servico_ao_aluno", "calendario-dezembro", texto)

    texto = (
        f"Aluno: **{st['name']}** · Curso: **{st['course']}**\n"
        f"Previsão de conclusão: **{st['graduation_forecast']}** "
        f"({st['completed_pct']}% concluído / {st['remaining_pct']}% restante)."
    )
    return ("agent_7_servico_ao_aluno", "calendario-previsao-conclusao", texto)


STOPWORDS = {
    "a", "o", "as", "os", "de", "do", "da", "dos", "das", "em", "no", "na",
    "nos", "nas", "para", "pra", "por", "com", "sem", "que", "qual", "quais",
    "como", "onde", "quando", "eu", "meu", "minha", "me", "te", "se", "um", "uma",
    "oi", "ola", "favor", "quero", "saber", "faco", "posso", "tem", "ter",
}


def search_db(message: str) -> tuple[AgentId, str, str, int] | None:
    norm_msg = normalize_text(message).strip(" ?!.,")
    if not norm_msg:
        return None

    with _get_conn() as conn:
        ensure_learning_tables(conn)

        learned_exact = conn.execute(
            "SELECT agent_id, topic, answer FROM learned_questions WHERE question_norm = ?",
            (norm_msg,),
        ).fetchone()
        if learned_exact:
            return (learned_exact[0], learned_exact[1], learned_exact[2], 100)

        kb_exact = conn.execute(
            "SELECT agent_id, topic, answer FROM knowledge_base WHERE question_norm = ?",
            (norm_msg,),
        ).fetchone()
        if kb_exact:
            return (kb_exact[0], kb_exact[1], kb_exact[2], 100)

        tokens = [re.sub(r"[^a-z0-9]", "", tok) for tok in norm_msg.split()]
        meaningful = [t for t in tokens if len(t) >= 3 and t not in STOPWORDS]

        if meaningful:
            fts_query = " OR ".join(f'"{t}"' for t in meaningful[:8])
            try:
                fts_rows = conn.execute(
                    """
                    SELECT question_norm, topic, agent_id, answer, bm25(knowledge_fts) AS rank
                    FROM knowledge_fts
                    WHERE knowledge_fts MATCH ?
                    ORDER BY rank
                    LIMIT 15
                    """,
                    (fts_query,),
                ).fetchall()

                best_hit: tuple[AgentId, str, str, int] | None = None
                best_overlap = 0.0
                msg_set = set(meaningful)
                for q_norm, topic, agent_id, answer, _ in fts_rows:
                    q_tokens = {w for w in q_norm.split() if len(w) >= 3 and w not in STOPWORDS}
                    if not q_tokens:
                        continue
                    common = len(msg_set & q_tokens)
                    overlap = common / max(len(msg_set), 1)
                    if common >= 1 and overlap > best_overlap:
                        best_overlap = overlap
                        best_hit = (agent_id, topic, answer, int(overlap * 100))

                if best_hit and best_overlap >= 0.45:
                    return best_hit
            except sqlite3.OperationalError:
                pass

    return None


def _extract_json_object(raw_text: str) -> str:
    cleaned = (raw_text or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        return cleaned[start : end + 1]
    return cleaned


def _call_vercel_ai_sync(system_prompt: str, user_prompt: str) -> str:
    if not VERCEL_AI_URL and not VERCEL_AI_KEY:
        raise RuntimeError("API da Vercel não configurada")

    endpoint = VERCEL_AI_URL or "https://ai-gateway.vercel.sh/v1/chat/completions"
    payload = {
        "model": MODEL_NAME,
        "temperature": 0.3,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    headers = {"Content-Type": "application/json"}
    if VERCEL_AI_KEY:
        headers["Authorization"] = f"Bearer {VERCEL_AI_KEY}"

    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )

    for attempt in range(2):
        try:
            with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT_SECONDS) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                choices = body.get("choices") or []
                if choices:
                    msg = choices[0].get("message") or {}
                    content = msg.get("content")
                    if isinstance(content, str) and content.strip():
                        return content.strip()
                if isinstance(body.get("reply"), str) and body["reply"].strip():
                    return body["reply"].strip()
                if isinstance(body.get("text"), str) and body["text"].strip():
                    return body["text"].strip()
                raise RuntimeError("Resposta vazia da API da Vercel")
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 502, 503, 504) and attempt == 0:
                time.sleep(0.4)
                continue
            detail = exc.read().decode("utf-8", errors="ignore")
            raise RuntimeError(f"HTTP {exc.code} na API da Vercel: {detail}") from exc


def _classify_and_answer_sync(message: str, history: list[str]) -> RouteDecision:
    if not VERCEL_AI_URL and not VERCEL_AI_KEY:
        return RouteDecision(
            target_agent="agent_1_generalista",
            topic="atendimento-geral",
            sentiment="neutro",
            needs_human=False,
            direct_reply=NOT_UNDERSTOOD_REPLY,
        )

    instruction = """Você é o assistente acadêmico Asker.
Responda de forma útil, clara e objetiva em português para qualquer pergunta do usuário, mesmo que não esteja previamente programada.
Classifique a mensagem em um dos agentes abaixo e responda SOMENTE em JSON válido com as chaves:
- target_agent: um de "agent_1_generalista", "agent_2_financeiro", "agent_3_vida_academica", "agent_4_secretario", "agent_5_suporte_tecnologico", "agent_6_ingresso_comercial", "agent_7_servico_ao_aluno"
- topic: slug curto em minúsculas com hífen
- sentiment: um de "positivo", "neutro", "negativo", "urgente"
- needs_human: booleano (true apenas se pedir explicitamente falar com atendente/humano)
- direct_reply: resposta completa e útil em português para o usuário

Agentes:
- agent_1_generalista: saudações ou dúvidas gerais fora de um setor específico.
- agent_2_financeiro: fatura, boleto, vencimento, débitos, negociação, descontos, comprovantes, rematrícula, pagamentos.
- agent_3_vida_academica: histórico, notas, frequência/faltas, quadro de aulas, trancar matrícula, aproveitamento, formatura.
- agent_4_secretario: declarações, atestados, diplomas, carteirinha estudantil, documentos, protocolos.
- agent_5_suporte_tecnologico: login, senha, AVA, app, acesso, tecnologia.
- agent_6_ingresso_comercial: nota do ENEM, bolsas, processo seletivo, cursos, matrícula.
- agent_7_servico_ao_aluno: biblioteca, estágios, atividades complementares, calendário acadêmico, campus."""

    context_text = "\n".join(history[-4:])
    prompt = (
        f"Data e hora atuais: {current_date_text()}.\n\n"
        f"Histórico:\n{context_text}\n\nMensagem do usuário: {message}"
    )

    raw_reply = _call_vercel_ai_sync(instruction, prompt)
    try:
        parsed_json = _extract_json_object(raw_reply)
        return RouteDecision.model_validate_json(parsed_json)
    except Exception:
        return RouteDecision(
            target_agent="agent_1_generalista",
            topic="resposta-api-vercel",
            sentiment="neutro",
            needs_human=False,
            direct_reply=raw_reply,
        )


def _ask_identifier_response(
    session_id: str,
    lookup_key: str,
    agent_id: AgentId,
    ask_text: str,
    history: list[str],
) -> dict:
    pending_lookup[session_id] = lookup_key
    reply = attach_followup(ask_text, session_id, "none")
    return _record_response(session_id, history, agent_id, f"aguardando-identificacao-{lookup_key}", reply)


def _ask_due_day_response(session_id: str, history: list[str]) -> dict:
    pending_due_day.add(session_id)
    ask_text = "Qual dia de vencimento você deseja para a mensalidade? Digite um número de **1 até 31**."
    reply = attach_followup(ask_text, session_id, "none")
    return _record_response(session_id, history, "agent_2_financeiro", "aguardando-dia-vencimento", reply)


def _resolve_active_menu_option(
    session_id: str,
    menu_name: str,
    option: str,
    known_student: dict | None,
    history: list[str],
) -> dict | None:
    if menu_name == "financeiro":
        if option == "1":
            if not known_student:
                return _ask_identifier_response(
                    session_id, "menu-financeiro-1", "agent_2_financeiro",
                    "Para consultar o valor e o vencimento da sua mensalidade, por favor me informe sua **matrícula (RA)** ou **CPF**.",
                    history,
                )
            chosen_agent, topic, raw_reply = format_student_response("mensalidade", known_student)
            return _record_response(session_id, history, chosen_agent, topic, attach_followup(raw_reply, session_id, "option"))

        if option == "2":
            if not known_student:
                return _ask_identifier_response(
                    session_id, "menu-financeiro-2", "agent_2_financeiro",
                    "Para consultar sua bolsa ou benefício ativo, por favor me informe sua **matrícula (RA)** ou **CPF**.",
                    history,
                )
            chosen_agent, topic, raw_reply = format_student_response("bolsa", known_student)
            return _record_response(session_id, history, chosen_agent, topic, attach_followup(raw_reply, session_id, "option"))

        if option == "3":
            return _record_response(
                session_id, history, "agent_2_financeiro", "parcelamento-rematricula",
                attach_followup("Sim, a rematrícula pode ser parcelada em até 12x sem juros.", session_id, "option"),
            )

        if option == "4":
            return _record_response(
                session_id, history, "agent_2_financeiro", "boleto-comprovante",
                attach_followup(PAYMENT_CHANNEL_REPLY, session_id, "option"),
            )

    if menu_name == "vida_academica":
        if option == "1":
            if not known_student:
                return _ask_identifier_response(
                    session_id, "menu-vida_academica-1", "agent_3_vida_academica",
                    "Para consultar suas notas e aproveitamento geral, por favor me informe sua **matrícula (RA)** ou **CPF**.",
                    history,
                )
            chosen_agent, topic, raw_reply = format_student_response("notas", known_student)
            return _record_response(session_id, history, chosen_agent, topic, attach_followup(raw_reply, session_id, "option"))

        if option == "2":
            if not known_student:
                return _ask_identifier_response(
                    session_id, "menu-vida_academica-2", "agent_3_vida_academica",
                    "Para consultar sua frequência e faltas por disciplina, por favor me informe sua **matrícula (RA)** ou **CPF**.",
                    history,
                )
            chosen_agent, topic, raw_reply = format_student_response("faltas", known_student)
            return _record_response(session_id, history, chosen_agent, topic, attach_followup(raw_reply, session_id, "option"))

        if option == "3":
            active_menu[session_id] = "calendario"
            chosen_agent, topic, cal_menu_text = CARD_MENUS["calendario"]
            return _record_response(session_id, history, chosen_agent, topic, attach_followup(cal_menu_text, session_id, "none"))

        if option == "4":
            return _record_response(
                session_id, history, "agent_3_vida_academica", "trancamento-matricula",
                attach_followup(LOCK_ENROLLMENT_REPLY, session_id, "option"),
            )

    if menu_name == "servicos_estagio":
        if option == "1":
            stage_topic, stage_text = get_stage_reply(known_student)
            return _record_response(session_id, history, "agent_7_servico_ao_aluno", stage_topic, attach_followup(stage_text, session_id, "option"))

        if option == "2":
            return _record_response(session_id, history, "agent_7_servico_ao_aluno", "biblioteca-reforma", attach_followup(LIBRARY_REFORM_REPLY, session_id, "option"))

        if option == "3":
            return _record_response(
                session_id, history, "agent_4_secretario", "documentos-declaracoes",
                attach_followup(
                    "Declarações, atestados, certificados, carteirinha estudantil e protocolos são solicitados pela Secretaria Acadêmica no portal/aplicativo da instituição.",
                    session_id, "option",
                ),
            )

    if menu_name == "calendario" and option in {"1", "2", "3"}:
        if not known_student:
            return _ask_identifier_response(
                session_id, f"menu-calendario-{option}", "agent_7_servico_ao_aluno",
                "Para consultar essa informação do calendário, por favor me informe sua **matrícula (RA)** ou **CPF**.",
                history,
            )
        chosen_agent, topic, raw_reply = format_calendar_option_response(option, known_student)
        return _record_response(session_id, history, chosen_agent, topic, attach_followup(raw_reply, session_id, "option"))

    return None


@app.on_event("startup")
def on_startup():
    init_db()


@app.get("/db-stats")
async def db_stats():
    init_db()
    with _get_conn() as conn:
        total_kb = conn.execute("SELECT COUNT(*) FROM knowledge_base").fetchone()[0]
        total_learned = conn.execute("SELECT COUNT(*) FROM learned_questions").fetchone()[0]
        by_topic = conn.execute(
            "SELECT topic, COUNT(*) AS qtd FROM knowledge_base GROUP BY topic ORDER BY qtd DESC"
        ).fetchall()
    return {
        "total_hyper_db_rows": total_kb,
        "total_learned_questions": total_learned,
        "topics_breakdown": [{"topic": t, "rows": q} for t, q in by_topic],
    }


@app.get("/learned")
async def get_learned_items():
    init_db()
    with _get_conn() as conn:
        conn.row_factory = sqlite3.Row
        learned = [
            dict(r)
            for r in conn.execute(
                "SELECT id, agent_id, topic, question_raw, answer, hits, updated_at FROM learned_questions ORDER BY hits DESC, id DESC"
            ).fetchall()
        ]
    return {
        "total_learned_questions": len(learned),
        "learned_questions": learned,
    }


@app.post("/chat")
@app.post("/api/chat")
async def chat_endpoint(payload: ChatRequest):
    init_db()
    history = sessions_history.setdefault(payload.session_id, [])
    history.append(f"Aluno: {payload.message}")

    found_now = find_student_by_identifier(payload.message)
    if found_now:
        session_students[payload.session_id] = found_now

    known_student = session_students.get(payload.session_id)

    if payload.session_id in pending_due_day:
        if not known_student:
            if found_now:
                known_student = found_now
            else:
                return _ask_identifier_response(
                    payload.session_id, "alterar-vencimento", "agent_2_financeiro",
                    "Para alterar a data de vencimento, por favor me informe sua **matrícula (RA)** ou **CPF**.",
                    history,
                )

        parsed_day = parse_due_day_input(payload.message)
        if parsed_day is None or parsed_day < 1 or parsed_day > 31:
            return _record_response(
                payload.session_id, history, "agent_2_financeiro", "vencimento-invalido",
                attach_followup(INVALID_DUE_DAY_REPLY, payload.session_id, "none"),
            )

        pending_due_day.discard(payload.session_id)
        st = known_student["student"]
        update_student_due_day(str(st["ra"]), parsed_day)
        st["tuition_due_day"] = parsed_day
        student_name = str(st["name"])
        confirm_text = f"Certinho {student_name} a partir do próximo mês seu vencimento será todo dia {parsed_day}."
        return _record_response(
            payload.session_id, history, "agent_2_financeiro", "vencimento-alterado",
            attach_followup(confirm_text, payload.session_id, "general"),
        )

    current_menu = active_menu.get(payload.session_id)
    if current_menu == "atendimento_humano":
        human_choice = parse_human_subject_choice(payload.message)
        if human_choice:
            active_menu.pop(payload.session_id, None)
            chosen_agent, topic = HUMAN_AGENT_OPTIONS[human_choice]
            return _record_response(
                payload.session_id, history, chosen_agent, topic,
                HUMAN_HANDOFF_CONFIRMED_REPLY, needs_human=True,
            )

    if is_human_handoff_request(payload.message):
        active_menu[payload.session_id] = "atendimento_humano"
        return _record_response(
            payload.session_id, history, "agent_1_generalista", "menu-atendimento-humano",
            HUMAN_HANDOFF_MENU_REPLY, needs_human=True,
        )

    card_trigger = detect_card_menu_trigger(payload.message)
    if card_trigger:
        active_menu[payload.session_id] = card_trigger
        chosen_agent, topic, menu_text = CARD_MENUS[card_trigger]
        return _record_response(payload.session_id, history, chosen_agent, topic, attach_followup(menu_text, payload.session_id, "none"))

    digit = parse_menu_digit(payload.message)
    if digit and current_menu:
        menu_res = _resolve_active_menu_option(payload.session_id, current_menu, digit, known_student, history)
        if menu_res:
            return menu_res

    if found_now:
        pending_item = pending_lookup.pop(payload.session_id, None)
        if pending_item == "alterar-vencimento":
            active_menu.pop(payload.session_id, None)
            return _ask_due_day_response(payload.session_id, history)

        if pending_item and pending_item.startswith("menu-"):
            _, m_name, opt = pending_item.split("-", 2)
            active_menu[payload.session_id] = m_name
            menu_res = _resolve_active_menu_option(payload.session_id, m_name, opt, found_now, history)
            if menu_res:
                return menu_res

        active_menu.pop(payload.session_id, None)
        intent = detect_lookup_intent(payload.message)
        active_intent = intent or pending_item or "notas"
        chosen_agent, topic, raw_reply = format_student_response(active_intent, found_now)
        return _record_response(payload.session_id, history, chosen_agent, topic, attach_followup(raw_reply, payload.session_id, "general"))

    active_menu.pop(payload.session_id, None)

    if is_change_shift_request(payload.message):
        return _record_response(payload.session_id, history, "agent_3_vida_academica", "mudanca-de-turno", attach_followup(CHANGE_SHIFT_REPLY, payload.session_id, "general"))

    if is_change_due_day_request(payload.message):
        if not known_student:
            return _ask_identifier_response(
                payload.session_id, "alterar-vencimento", "agent_2_financeiro",
                "Para alterar a data de vencimento da sua mensalidade, por favor me informe sua **matrícula (RA)** ou **CPF**.",
                history,
            )
        return _ask_due_day_response(payload.session_id, history)

    if is_greeting_message(payload.message):
        return _record_response(
            payload.session_id, history, "agent_1_generalista", "boas-vindas-humor",
            attach_followup(pick_greeting_reply(payload.session_id), payload.session_id, "none"),
            sentiment="positivo",
        )

    if is_lock_enrollment_request(payload.message):
        return _record_response(payload.session_id, history, "agent_3_vida_academica", "trancamento-matricula", attach_followup(LOCK_ENROLLMENT_REPLY, payload.session_id, "general"))

    if is_stage_request(payload.message):
        stage_topic, stage_text = get_stage_reply(known_student)
        return _record_response(payload.session_id, history, "agent_7_servico_ao_aluno", stage_topic, attach_followup(stage_text, payload.session_id, "general"))

    if is_library_request(payload.message):
        return _record_response(payload.session_id, history, "agent_7_servico_ao_aluno", "biblioteca-reforma", attach_followup(LIBRARY_REFORM_REPLY, payload.session_id, "general"))

    if is_calendar_menu_request(payload.message):
        active_menu[payload.session_id] = "calendario"
        chosen_agent, topic, cal_menu_text = CARD_MENUS["calendario"]
        return _record_response(payload.session_id, history, chosen_agent, topic, attach_followup(cal_menu_text, payload.session_id, "none"))

    contextual = resolve_contextual_followup(payload.message, payload.session_id)
    if contextual:
        chosen_agent, topic, raw_reply = contextual
        return _record_response(payload.session_id, history, chosen_agent, topic, attach_followup(raw_reply, payload.session_id, "general"))

    intent = detect_lookup_intent(payload.message)
    if intent:
        if known_student:
            chosen_agent, topic, raw_reply = format_student_response(intent, known_student)
            return _record_response(payload.session_id, history, chosen_agent, topic, attach_followup(raw_reply, payload.session_id, "general"))

        asks = {
            "quadro_aulas": ("agent_3_vida_academica", "Para consultar o seu quadro de aulas, por favor me informe sua **matrícula (RA)** ou **CPF**."),
            "progresso": ("agent_3_vida_academica", "Para consultar o seu progresso no curso, por favor me informe sua **matrícula (RA)** ou **CPF**."),
            "notas": ("agent_3_vida_academica", "Para consultar suas notas e aproveitamento, por favor me informe sua **matrícula (RA)** ou **CPF**."),
            "faltas": ("agent_3_vida_academica", "Para consultar suas faltas por disciplina, por favor me informe sua **matrícula (RA)** ou **CPF**."),
        }
        ag, txt = asks.get(
            intent,
            ("agent_2_financeiro", "Para consultar o vencimento, valor e bolsa da sua mensalidade, por favor me informe sua **matrícula (RA)** ou **CPF**."),
        )
        return _ask_identifier_response(payload.session_id, intent, ag, txt, history)

    db_hit = search_db(payload.message)
    if db_hit:
        chosen_agent, topic, raw_reply, _ = db_hit
        reply = attach_followup(raw_reply, payload.session_id, "general")
        needs_human = False
        sentiment = "neutro"
    else:
        try:
            decision = await asyncio.wait_for(
                asyncio.to_thread(_classify_and_answer_sync, payload.message, history),
                timeout=REQUEST_TIMEOUT_SECONDS,
            )
            chosen_agent = decision.target_agent
            topic = decision.topic
            needs_human = decision.needs_human
            sentiment = decision.sentiment

            if needs_human:
                raw_reply = (
                    "Entendi a sua solicitação. Como esse ponto exige análise específica, "
                    "vou encaminhar seu caso para o atendimento humano."
                )
            else:
                raw_reply = (decision.direct_reply or "").strip() or NOT_UNDERSTOOD_REPLY
        except Exception as exc:
            print(f"ERRO API VERCEL: {exc}")
            chosen_agent = "agent_1_generalista"
            topic = "nao-entendido"
            needs_human = False
            sentiment = "neutro"
            raw_reply = NOT_UNDERSTOOD_REPLY

        if (VERCEL_AI_URL or VERCEL_AI_KEY) and not needs_human and raw_reply != NOT_UNDERSTOOD_REPLY:
            learn_from_interaction(payload.message, chosen_agent, topic, raw_reply)

        reply = attach_followup(
            raw_reply,
            payload.session_id,
            "none" if raw_reply == NOT_UNDERSTOOD_REPLY else "general",
        )

    return _record_response(
        payload.session_id,
        history,
        chosen_agent,
        topic,
        reply,
        sentiment=sentiment,
        needs_human=needs_human,
    )


# A rota "pega-tudo" fica por último para não engolir /db-stats, /learned e /api/*.
@app.get("/", response_class=HTMLResponse)
@app.get("/{full_path:path}", response_class=HTMLResponse)
async def catch_all_html(request: Request, full_path: str = ""):
    if full_path.startswith("api/"):
        return JSONResponse(status_code=404, content={"detail": "Not Found"})
    init_db()
    return templates.TemplateResponse(request=request, name="index.html")
