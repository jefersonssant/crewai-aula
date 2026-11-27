from dotenv import load_dotenv
from crewai import Agent, Task, Crew, Process, LLM
from crewai.tools import tool

load_dotenv()

modelo = LLM(
    model="gemini/gemini-3.5-flash-lite",
    temperature=0.2
)

@tool("Consultar catalogo")
def consultar_catalogo(produto: str) -> str:
    """Consulta informações disponíveis sobre um produto."""

    catalogo = {
        "garrafa térmica": (
            "Garrafa térmica de 750ml, aço inoxidável",
            "mantém bebidas quentes por até 6 horas."
        )
    }

    produto = produto.lower().strip()

    return catalogo.get(
        produto,
        "Produto não encontrado no catalogo"
    )

pesquisador = Agent(
    role="Pesquisador de Produtos",
    goal="Consultar e Organizar informações do catalogo",
    backstory="Você é especialista em pesquisa de produtos",
    tools=[consultar_catalogo],
    llm=modelo,
    verbose=True,
    allow_delegation=False,
    max_iter=3,
    max_execution_time=60
)

analista = Agent(
    role="Analista e Redator",
    goal="Criar uma apresentação clara do produto",
    backstory="Você transforma informações técnicas em textos simples",
    llm=modelo,
    verbose=True,
    allow_delegation=False,
    max_iter=3,
    max_execution_time=60
)

tarefa_pesquisa = Task(
    description=(
        "Consulte o catálogo sobre o produto {produto}. "
        "Organize as características encontradas. "
        "Não invente informações."
    ),
    expected_output="Características do produto encontradas no catálogo.",
    agent=pesquisador
)

tarefa_analise = Task(
    description=(
        "Utilize a pesquisa anterior para criar uma apresentação "
        "resumida do produto {produto}. Não invente características."
    ),
    expected_output="Texto curto de apresentação do produto.",
    agent=analista,
    context=[tarefa_pesquisa]
)

equipe = Crew(
    agents=[pesquisador, analista],
    tasks=[tarefa_pesquisa, tarefa_analise],
    process=Process.sequential,
    verbose=True
)

resultado = equipe.kickoff(
    inputs={"produto": "garrafa térmica"}
)

print("\nRESULTADO FINAL:")
print(resultado.raw)