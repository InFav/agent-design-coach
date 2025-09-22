#!/usr/bin/env python3
"""
Intelligent Agent Design Coach using OpenAI API for problem analysis and design generation.
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional, Literal, Dict, Any
import json
from datetime import datetime
import openai
import os

# ---------- Configuration ----------
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
openai.api_key = OPENAI_API_KEY

# ---------- Glean Agent Library Data ----------
GLEAN_AGENT_LIBRARY = {
    "content_creation": [
        {
            "name": "Ghostwriter",
            "description": "Drafts content in your voice or someone else's using past work and shared context.",
            "category": "All teams",
            "use_case": "Content generation, email drafting, document creation"
        },
        {
            "name": "Prospect outreach email",
            "description": "Reach out with confidence using personalized emails built on research your reps can trust.",
            "category": "Sales",
            "use_case": "Sales outreach, lead generation, personalized communication"
        },
        {
            "name": "Support follow-up email",
            "description": "Write faster, more consistent replies to support tickets, automatically.",
            "category": "Support",
            "use_case": "Customer support, ticket responses, communication automation"
        }
    ],
    "meeting_management": [
        {
            "name": "Meeting recap",
            "description": "Get instant meeting summaries with key takeaways, action items, and stakeholder context.",
            "category": "All teams",
            "use_case": "Meeting documentation, action item tracking, stakeholder communication"
        },
        {
            "name": "Daily meeting action summary",
            "description": "Get a clear summary of action items from every meeting — delivered automatically.",
            "category": "All teams",
            "use_case": "Action item tracking, meeting follow-up, productivity management"
        },
        {
            "name": "Intelligent reminders",
            "description": "Finds your open action items across meetings, messages, and docs.",
            "category": "All teams",
            "use_case": "Task management, reminder automation, productivity tracking"
        }
    ],
    "support_operations": [
        {
            "name": "Support documentation from ticket",
            "description": "Get ahead of common support issues by turning real tickets into ready-to-publish help docs.",
            "category": "IT Operations",
            "use_case": "Knowledge base creation, documentation automation, support efficiency"
        },
        {
            "name": "Support ticket next steps",
            "description": "Get consistent, high-quality next steps to resolve support issues faster.",
            "category": "Support",
            "use_case": "Ticket resolution, process standardization, support efficiency"
        },
        {
            "name": "Detailed support ticket timeline",
            "description": "Generate a clear, end-to-end timeline of every support interaction.",
            "category": "Support",
            "use_case": "Ticket analysis, customer journey tracking, support optimization"
        },
        {
            "name": "Customer sentiment score",
            "description": "A real-time view of customer health, ready whenever you need it.",
            "category": "Support",
            "use_case": "Customer health monitoring, sentiment analysis, proactive support"
        }
    ],
    "engineering": [
        {
            "name": "Pull request review",
            "description": "Streamline code reviews with automated feedback, context, and documentation alignment.",
            "category": "Engineering",
            "use_case": "Code review automation, quality assurance, development efficiency"
        },
        {
            "name": "Launch documentation",
            "description": "Automate release documentation with just a few clicks.",
            "category": "Engineering",
            "use_case": "Release management, documentation automation, project communication"
        },
        {
            "name": "Engineering self-evaluation",
            "description": "Automatically generate a structured self-assessment based on your work and contributions during the review period.",
            "category": "Engineering",
            "use_case": "Performance reviews, self-assessment, career development"
        },
        {
            "name": "Engineering project onboarding",
            "description": "Get up to speed on engineering projects faster with a complete view of project docs, code, tickets, and owners.",
            "category": "Engineering",
            "use_case": "Project onboarding, knowledge transfer, team efficiency"
        }
    ],
    "sales_operations": [
        {
            "name": "Account snapshot",
            "description": "Get a complete view of any customer account in seconds.",
            "category": "Sales",
            "use_case": "Account management, customer insights, sales preparation"
        },
        {
            "name": "Deal loss insights",
            "description": "Get clarity on why you're losing deals — and what to do about it.",
            "category": "Sales",
            "use_case": "Sales analysis, deal optimization, revenue improvement"
        }
    ],
    "it_operations": [
        {
            "name": "IT help desk",
            "description": "Resolve IT issues faster with an agent that answers questions and files tickets for you.",
            "category": "IT Operations",
            "use_case": "IT support automation, ticket management, user assistance"
        }
    ],
    "delegation_management": [
        {
            "name": "Delegation tracker",
            "description": "Surfaces all the asks you've made that haven't gotten a response.",
            "category": "All teams",
            "use_case": "Task tracking, delegation management, follow-up automation"
        }
    ]
}

# ---------- Models ----------
NodeType = Literal["TRIGGER", "SEARCH", "THINK", "RESPOND", "BRANCH", "LOOP", "SUBAGENT", "ACTION"]

class Node(BaseModel):
    id: str
    type: NodeType
    title: str
    instruction: str
    rationale: str
    inputs: List[str] = []
    outputs: List[str] = []
    condition: Optional[str] = None  # for BRANCH/LOOP

class ProblemAnalysis(BaseModel):
    domain: str
    complexity: str  # "simple", "moderate", "complex"
    requires_branching: bool
    requires_looping: bool
    key_entities: List[str]
    data_sources: List[str]
    expected_outputs: List[str]
    constraints: List[str]
    confidence: float

class SubAgent(BaseModel):
    name: str
    description: str
    category: str  # "All teams", "Support", "Engineering", "Sales", "IT Operations"
    use_case: str
    integration_points: List[str]  # Where it fits in the main flow
    rationale: str  # Why this sub-agent is recommended

class Plan(BaseModel):
    problem: str
    analysis: ProblemAnalysis
    summary: str
    recommended_pattern: List[str]
    nodes: List[Node]
    when_to_branch: List[str]
    when_to_loop: List[str]
    glean_builder_checklist: List[str]
    recommended_subagents: List[SubAgent] = []
    mermaid: str
    timestamp: str = Field(default_factory=lambda: datetime.utcnow().isoformat() + "Z")

class ConversationMessage(BaseModel):
    role: str  # "user" or "assistant"
    content: str
    timestamp: str = Field(default_factory=lambda: datetime.utcnow().isoformat() + "Z")

class ConversationSession(BaseModel):
    session_id: str
    messages: List[ConversationMessage] = []
    current_problem_statement: str = ""
    created_at: str = Field(default_factory=lambda: datetime.utcnow().isoformat() + "Z")
    updated_at: str = Field(default_factory=lambda: datetime.utcnow().isoformat() + "Z")

class ProblemIn(BaseModel):
    problem: str
    preferences: Optional[Dict] = None  # future use (tone, data sources, etc.)

class ConversationIn(BaseModel):
    session_id: str
    user_message: str

class FollowUpResponse(BaseModel):
    follow_up_question: Optional[str] = None
    current_problem_statement: str
    conversation_complete: bool = False
    suggested_agent_domains: List[str] = []

# ---------- Conversation Storage ----------
conversation_sessions: Dict[str, ConversationSession] = {}

def get_or_create_session(session_id: str) -> ConversationSession:
    """Get existing session or create new one."""
    if session_id not in conversation_sessions:
        conversation_sessions[session_id] = ConversationSession(session_id=session_id)
    return conversation_sessions[session_id]

def update_session_timestamp(session: ConversationSession):
    """Update session timestamp."""
    session.updated_at = datetime.utcnow().isoformat() + "Z"

# ---------- AI-Powered Analysis ----------

def analyze_problem_with_ai(problem: str) -> ProblemAnalysis:
    """Use OpenAI to intelligently analyze the problem statement."""
    
    system_prompt = """You are an expert AI agent designer. Analyze the given problem statement and extract key information for designing an intelligent agent.

Return a JSON response with the following structure:
{
    "domain": "primary domain (e.g., 'support', 'sales', 'content_creation', 'data_analysis', 'workflow_automation', 'research', 'communication', 'generic')",
    "complexity": "simple|moderate|complex",
    "requires_branching": true/false,
    "requires_looping": true/false,
    "key_entities": ["list of important entities mentioned"],
    "data_sources": ["list of data sources that would be needed"],
    "expected_outputs": ["list of expected output types"],
    "constraints": ["list of any constraints or requirements"],
    "confidence": 0.0-1.0
}

Consider:
- What domain does this problem belong to?
- How complex is the workflow (simple linear vs multi-step with decisions)?
- Does it need conditional logic (branching) based on data or user input?
- Does it need to process multiple items (looping)?
- What entities, data sources, and outputs are involved?
- What constraints or special requirements exist?"""

    try:
        client = openai.OpenAI(api_key=OPENAI_API_KEY)
        response = client.chat.completions.create(
            model="gpt-4",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Problem: {problem}"}
            ],
            temperature=0.3
        )
        
        analysis_text = response.choices[0].message.content
        analysis_data = json.loads(analysis_text)
        
        return ProblemAnalysis(**analysis_data)
        
    except Exception as e:
        print(f"Error in AI analysis: {e}")
        # Fallback to basic analysis
        return ProblemAnalysis(
            domain="generic",
            complexity="moderate",
            requires_branching=False,
            requires_looping=False,
            key_entities=[],
            data_sources=[],
            expected_outputs=[],
            constraints=[],
            confidence=0.5
        )

def generate_nodes_with_ai(problem: str, analysis: ProblemAnalysis) -> List[Node]:
    """Use OpenAI to generate intelligent agent nodes based on problem analysis."""
    
    system_prompt = """You are an expert AI agent designer. Generate a sequence of nodes for an intelligent agent based on the problem analysis.

The agent should follow the pattern: TRIGGER → SEARCH → THINK → RESPOND, with optional BRANCH and LOOP nodes.

Return a JSON response with this structure:
{
    "nodes": [
        {
            "id": "n1",
            "type": "TRIGGER|SEARCH|THINK|RESPOND|BRANCH|LOOP|SUBAGENT|ACTION",
            "title": "Clear, descriptive title",
            "instruction": "Specific instruction for this step",
            "rationale": "Why this step is needed",
            "inputs": ["list of input names"],
            "outputs": ["list of output names"],
            "condition": "condition for BRANCH/LOOP nodes (optional)"
        }
    ]
}

Guidelines:
- Start with TRIGGER to capture user input
- Add SEARCH nodes to gather relevant data
- Include THINK to process and structure information
- Add BRANCH if conditional logic is needed
- Add LOOP if processing multiple items
- End with RESPOND to generate final output
- Use clear, specific instructions
- Make inputs/outputs explicit and meaningful
- Keep rationale focused on user value"""

    try:
        client = openai.OpenAI(api_key=OPENAI_API_KEY)
        response = client.chat.completions.create(
            model="gpt-4",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"""
Problem: {problem}

Analysis:
- Domain: {analysis.domain}
- Complexity: {analysis.complexity}
- Requires Branching: {analysis.requires_branching}
- Requires Looping: {analysis.requires_looping}
- Key Entities: {', '.join(analysis.key_entities)}
- Data Sources: {', '.join(analysis.data_sources)}
- Expected Outputs: {', '.join(analysis.expected_outputs)}
- Constraints: {', '.join(analysis.constraints)}
"""}
            ],
            temperature=0.4
        )
        
        response_text = response.choices[0].message.content
        response_data = json.loads(response_text)
        
        nodes = []
        for i, node_data in enumerate(response_data["nodes"]):
            node = Node(
                id=node_data["id"],
                type=node_data["type"],
                title=node_data["title"],
                instruction=node_data["instruction"],
                rationale=node_data["rationale"],
                inputs=node_data.get("inputs", []),
                outputs=node_data.get("outputs", []),
                condition=node_data.get("condition")
            )
            nodes.append(node)
        
        return nodes
        
    except Exception as e:
        print(f"Error in AI node generation: {e}")
        # Fallback to basic nodes
        return [
            Node(
                id="n1", type="TRIGGER", title="User provides input",
                instruction="Capture the user's request or input.",
                rationale="Start the agent workflow with clear input requirements.",
                inputs=["user_input"], outputs=["input_context"]
            ),
            Node(
                id="n2", type="SEARCH", title="Gather relevant information",
                instruction="Search for relevant data and context.",
                rationale="Ground the agent in available information.",
                inputs=["input_context"], outputs=["search_results"]
            ),
            Node(
                id="n3", type="THINK", title="Process and analyze",
                instruction="Analyze the gathered information and structure the approach.",
                rationale="Transform raw data into actionable insights.",
                inputs=["search_results"], outputs=["analysis"]
            ),
            Node(
                id="n4", type="RESPOND", title="Generate response",
                instruction="Create a clear, helpful response based on the analysis.",
                rationale="Provide value to the user with actionable output.",
                inputs=["analysis"], outputs=["final_response"]
            )
        ]

def to_mermaid(nodes: List[Node]) -> str:
    """Generate Mermaid flowchart from nodes."""
    lines = ["flowchart TD"]
    label = {
        "TRIGGER": "Trigger", "SEARCH": "Search", "THINK": "Think",
        "RESPOND": "Respond", "BRANCH": "Branch?", "LOOP": "Loop", 
        "SUBAGENT": "Sub-agent", "ACTION": "Action"
    }
    
    # Add nodes
    for n in nodes:
        shape = {
            "TRIGGER": "([{}])", 
            "RESPOND": "([{}])",
            "BRANCH": "{{{}}}", 
            "LOOP": "[[{}]]"
        }.get(n.type, "[{}]")
        title = f"{label[n.type]}: {n.title}"
        lines.append(f'  {n.id} {shape.format(title)}')
    
    # Add connections
    for i in range(len(nodes)-1):
        a, b = nodes[i], nodes[i+1]
        edge = "-->" 
        if a.type == "BRANCH":
            edge = "-- yes -->"
        lines.append(f"  {a.id} {edge} {b.id}")
        if a.type == "BRANCH":
            # Add 'no' edge for branching
            lines.append(f"  {a.id} -- no --> {b.id}")

    return "\n".join(lines)

def generate_glean_checklist_with_ai(analysis: ProblemAnalysis, nodes: List[Node]) -> List[str]:
    """Generate intelligent checklist using AI."""
    
    system_prompt = """Generate a practical checklist for implementing this agent design in Glean's agent builder.

Return a JSON response with this structure:
{
    "checklist": ["list of specific, actionable implementation steps"]
}

Focus on:
- Glean-specific features and capabilities
- Domain-specific best practices
- Implementation details for the specific node types
- Testing and validation steps
- Common pitfalls to avoid"""

    try:
        node_types = [n.type for n in nodes]
        has_branch = "BRANCH" in node_types
        has_loop = "LOOP" in node_types
        
        client = openai.OpenAI(api_key=OPENAI_API_KEY)
        response = client.chat.completions.create(
            model="gpt-4",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"""
Domain: {analysis.domain}
Complexity: {analysis.complexity}
Node Types: {', '.join(node_types)}
Has Branching: {has_branch}
Has Looping: {has_loop}
Key Entities: {', '.join(analysis.key_entities)}
Data Sources: {', '.join(analysis.data_sources)}
Expected Outputs: {', '.join(analysis.expected_outputs)}
"""}
            ],
            temperature=0.3
        )
        
        response_text = response.choices[0].message.content
        response_data = json.loads(response_text)
        return response_data["checklist"]
        
    except Exception as e:
        print(f"Error generating checklist: {e}")
        # Fallback checklist
        return [
            "Create Agent → choose Chat or Form trigger",
            "Write a one-sentence mission for the agent",
            "Add Search steps for data gathering",
            "Add Think step for processing",
            "Add Respond step with clear formatting",
            "Test with realistic inputs and iterate"
        ]

def generate_follow_up_question(conversation_history: List[ConversationMessage]) -> str:
    """Generate intelligent follow-up questions based on conversation history."""
    
    system_prompt = """You are a Product Manager conducting user research to identify pain points that could be automated with AI agents.

Your goal is to understand:
1. What repetitive tasks take up the user's time?
2. What information gaps slow down their work?
3. What manual processes could be streamlined?
4. What decisions require context that's hard to gather?

Generate ONE thoughtful follow-up question that digs deeper into potential automation opportunities. 
Be conversational, specific, and help uncover specific workflows or pain points.

Focus on gathering details about:
- Specific workflows and processes
- Time spent on tasks
- Information sources and data needs
- Pain points and inefficiencies
- Triggers that start processes

Examples of good questions:
- "When you mentioned [specific task], how much time does that typically take you?"
- "What information do you usually need to gather before making [specific decision]?"
- "How do you currently handle [specific process] when it comes up?"
- "What's the most frustrating part about [specific workflow]?"
- "What triggers this process to start?"
- "Where do you usually find the information you need for this?"

Keep it natural and conversational. If the user hasn't mentioned specific workflows yet, ask about their daily tasks."""

    # Build conversation context
    conversation_text = "\n".join([f"{msg.role}: {msg.content}" for msg in conversation_history[-10:]])
    
    try:
        client = openai.OpenAI(api_key=OPENAI_API_KEY)
        response = client.chat.completions.create(
            model="gpt-4",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Conversation so far:\n{conversation_text}"}
            ],
            temperature=0.7
        )
        
        return response.choices[0].message.content.strip()
        
    except Exception as e:
        print(f"Error generating follow-up question: {e}")
        return "Can you tell me more about the most time-consuming part of your day?"

def synthesize_problem_statement(conversation_history: List[ConversationMessage]) -> str:
    """Synthesize a problem statement from conversation history."""
    
    # Only synthesize if we have enough conversation context
    if len(conversation_history) < 2:
        return ""
    
    system_prompt = """You are a Product Manager synthesizing user research into a clear problem statement for AI agent automation.

Based on the conversation, identify the core pain point or workflow that could benefit from automation.
Create a concise problem statement that describes:
1. The trigger/input that starts the process
2. The current manual steps involved
3. The desired outcome/output
4. The pain points or inefficiencies

Format as: "When [trigger], I need to [current process] to [desired outcome], but [pain points]."

Examples:
- "When a customer reports a bug, I need to manually analyze error logs, search through past tickets, and determine the right team to escalate to, but this takes 30+ minutes and I often miss similar cases."
- "When I need to write emails in my boss's voice, I have to manually search through past emails, analyze their style, and compose the message, but this is time-consuming and inconsistent."

Be specific about the workflow and pain points mentioned in the conversation.
If the conversation doesn't contain enough detail about a specific workflow yet, return an empty string."""

    conversation_text = "\n".join([f"{msg.role}: {msg.content}" for msg in conversation_history])
    
    try:
        client = openai.OpenAI(api_key=OPENAI_API_KEY)
        response = client.chat.completions.create(
            model="gpt-4",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Conversation:\n{conversation_text}"}
            ],
            temperature=0.3
        )
        
        result = response.choices[0].message.content.strip()
        
        # Only return if we have a substantial problem statement
        if len(result) > 30 and "When" in result:
            return result
        else:
            return ""
        
    except Exception as e:
        print(f"Error synthesizing problem statement: {e}")
        return ""

def suggest_agent_domains(conversation_history: List[ConversationMessage]) -> List[str]:
    """Suggest potential agent domains based on conversation."""
    
    system_prompt = """Based on the conversation, suggest 2-3 potential agent domains that could address the user's needs.

Common domains: support, sales, content_creation, data_analysis, workflow_automation, research, communication, project_management, customer_service, lead_generation, document_processing, scheduling, reporting.

Return as a JSON list of domain names."""

    conversation_text = "\n".join([f"{msg.role}: {msg.content}" for msg in conversation_history[-5:]])
    
    try:
        client = openai.OpenAI(api_key=OPENAI_API_KEY)
        response = client.chat.completions.create(
            model="gpt-4",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Conversation:\n{conversation_text}"}
            ],
            temperature=0.3
        )
        
        domains_text = response.choices[0].message.content.strip()
        # Try to parse as JSON, fallback to simple list
        try:
            return json.loads(domains_text)
        except:
            return domains_text.split('\n')[:3]
        
    except Exception as e:
        print(f"Error suggesting domains: {e}")
        return ["workflow_automation", "communication"]

def recommend_glean_subagents(problem: str, analysis: ProblemAnalysis, nodes: List[Node]) -> List[SubAgent]:
    """Use AI to recommend relevant Glean Agent Library agents as sub-agents."""
    
    # Flatten all available agents for AI analysis
    all_agents = []
    for category, agents in GLEAN_AGENT_LIBRARY.items():
        for agent in agents:
            all_agents.append({
                "name": agent["name"],
                "description": agent["description"],
                "category": agent["category"],
                "use_case": agent["use_case"],
                "domain_category": category
            })
    
    system_prompt = """You are an expert AI agent architect. Analyze the main agent design and recommend relevant Glean Agent Library agents that could serve as sub-agents.

Available Glean Agent Library agents:
{agents}

For each recommended sub-agent, provide:
1. Which specific agent from the library to use
2. Where it fits in the main flow (which nodes it could replace or enhance)
3. Why it's a good fit for this specific problem
4. How it integrates with the main workflow

Return a JSON response with this structure:
{{
    "recommendations": [
        {{
            "name": "Agent name from library",
            "description": "Agent description",
            "category": "Agent category",
            "use_case": "Agent use case",
            "integration_points": ["list of where it fits in the main flow"],
            "rationale": "Why this sub-agent is recommended for this specific problem"
        }}
    ]
}}

Focus on:
- Agents that can handle specific sub-tasks in the main workflow
- Agents that complement the main agent's capabilities
- Agents that are relevant to the problem domain
- Practical integration points in the flow
- Maximum 3 recommendations to avoid overwhelming the user"""

    try:
        client = openai.OpenAI(api_key=OPENAI_API_KEY)
        response = client.chat.completions.create(
            model="gpt-4",
            messages=[
                {"role": "system", "content": system_prompt.format(agents=json.dumps(all_agents, indent=2))},
                {"role": "user", "content": f"""
Problem: {problem}

Analysis:
- Domain: {analysis.domain}
- Complexity: {analysis.complexity}
- Key Entities: {', '.join(analysis.key_entities)}
- Data Sources: {', '.join(analysis.data_sources)}
- Expected Outputs: {', '.join(analysis.expected_outputs)}

Main Agent Flow:
{json.dumps([{"id": n.id, "type": n.type, "title": n.title, "instruction": n.instruction} for n in nodes], indent=2)}
"""}
            ],
            temperature=0.4
        )
        
        response_text = response.choices[0].message.content
        response_data = json.loads(response_text)
        
        subagents = []
        for rec in response_data.get("recommendations", []):
            subagent = SubAgent(
                name=rec["name"],
                description=rec["description"],
                category=rec["category"],
                use_case=rec["use_case"],
                integration_points=rec["integration_points"],
                rationale=rec["rationale"]
            )
            subagents.append(subagent)
        
        return subagents
        
    except Exception as e:
        print(f"Error recommending sub-agents: {e}")
        return []

def build_plan(problem: str) -> Plan:
    """Build an intelligent agent plan using AI analysis."""
    
    # Analyze the problem with AI
    analysis = analyze_problem_with_ai(problem)
    
    # Generate nodes with AI
    nodes = generate_nodes_with_ai(problem, analysis)
    
    # Recommend relevant Glean Agent Library sub-agents
    recommended_subagents = recommend_glean_subagents(problem, analysis, nodes)
    
    # Generate Mermaid diagram
    mermaid = to_mermaid(nodes)
    
    # Generate intelligent checklist
    checklist = generate_glean_checklist_with_ai(analysis, nodes)
    
    # Generate when to branch/loop guidance
    when_branch = [
        "Existence checks (data found vs. not found)",
        "Confidence/score thresholds",
        "User approvals and confirmations",
        "Conditional logic based on data quality"
    ]
    
    when_loop = [
        "Process multiple similar items",
        "Iterative refinement until criteria met",
        "Batch processing of large datasets",
        "Chunked processing of long documents"
    ]
    
    # Extract core pattern
    pattern = [n.type for n in nodes if n.type in ["TRIGGER", "SEARCH", "THINK", "RESPOND"]]
    
    # Generate intelligent summary
    summary = f"AI-analyzed {analysis.domain} agent with {analysis.complexity} complexity. Pattern: {' → '.join(dict.fromkeys(pattern))}. Confidence: {analysis.confidence:.1%}."
    
    return Plan(
        problem=problem,
        analysis=analysis,
        summary=summary,
        recommended_pattern=pattern,
        nodes=nodes,
        when_to_branch=when_branch,
        when_to_loop=when_loop,
        glean_builder_checklist=checklist,
        recommended_subagents=recommended_subagents,
        mermaid=mermaid
    )

# ---------- App ----------
app = FastAPI(title="Agent Design Coach")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_credentials=True,
    allow_methods=["*"], allow_headers=["*"]
)

@app.get("/")
def root():
    return {"ok": True, "service": "Agent Design Coach"}

@app.post("/evaluate", response_model=Plan)
def evaluate(p: ProblemIn):
    return build_plan(p.problem)

@app.post("/conversation", response_model=FollowUpResponse)
def handle_conversation(conv: ConversationIn):
    """Handle conversation flow and generate follow-up questions."""
    
    # Get or create session
    session = get_or_create_session(conv.session_id)
    update_session_timestamp(session)
    
    # Add user message to conversation
    user_message = ConversationMessage(role="user", content=conv.user_message)
    session.messages.append(user_message)
    
    # Keep only last 10 messages
    if len(session.messages) > 10:
        session.messages = session.messages[-10:]
    
    # Check if this is the very first message (no previous conversation)
    if len(session.messages) == 1:
        # First message - start with the initial question
        initial_question = "What were the busiest parts of your day today? Maybe Glean can help! Let's talk."
        assistant_message = ConversationMessage(role="assistant", content=initial_question)
        session.messages.append(assistant_message)
        
        return FollowUpResponse(
            follow_up_question=initial_question,
            current_problem_statement="",
            conversation_complete=False,
            suggested_agent_domains=[]
        )
    
    # For all subsequent messages, synthesize problem statement first
    current_problem_statement = synthesize_problem_statement(session.messages)
    session.current_problem_statement = current_problem_statement
    
    # Generate follow-up question based on current conversation
    follow_up_question = generate_follow_up_question(session.messages)
    
    # Add assistant message
    assistant_message = ConversationMessage(role="assistant", content=follow_up_question)
    session.messages.append(assistant_message)
    
    # Suggest agent domains
    suggested_domains = suggest_agent_domains(session.messages)
    
    # Check if conversation seems complete (has enough context for a problem statement)
    conversation_complete = len(session.messages) >= 6 and len(current_problem_statement) > 50
    
    return FollowUpResponse(
        follow_up_question=follow_up_question,
        current_problem_statement=current_problem_statement,
        conversation_complete=conversation_complete,
        suggested_agent_domains=suggested_domains
    )

@app.get("/conversation/{session_id}")
def get_conversation(session_id: str):
    """Get conversation history for a session."""
    session = get_or_create_session(session_id)
    return {
        "session_id": session_id,
        "messages": [{"role": msg.role, "content": msg.content, "timestamp": msg.timestamp} for msg in session.messages],
        "current_problem_statement": session.current_problem_statement,
        "created_at": session.created_at,
        "updated_at": session.updated_at
    }

@app.put("/conversation/{session_id}/problem")
def update_problem_statement(session_id: str, problem: ProblemIn):
    """Update the problem statement for a session."""
    session = get_or_create_session(session_id)
    session.current_problem_statement = problem.problem
    update_session_timestamp(session)
    return {"success": True, "problem_statement": problem.problem}

@app.get("/patterns")
def patterns():
    return {
        "core": ["TRIGGER", "SEARCH", "THINK", "RESPOND"],
        "logic": ["BRANCH", "LOOP", "SUBAGENT"],
        "tips": {
            "branch": "Decide path based on existence/score/approval.",
            "loop": "Process lists; add stop conditions.",
            "subagent": "Extract reusable mini-flows."
        }
    }

