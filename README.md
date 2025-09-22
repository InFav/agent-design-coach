# Agent Design Coach

An intelligent AI-powered tool that helps design and optimize Glean AI agents with automatic sub-agent recommendations from the Glean Agent Library.

## Features

- **AI-Powered Analysis**: Uses OpenAI GPT-4 to analyze problem statements and generate intelligent agent designs
- **Visual Flow Design**: Interactive Mermaid diagrams showing agent workflows
- **Sub-Agent Integration**: Automatically recommends relevant Glean Agent Library agents as sub-agents
- **Visual Integration**: Shows exactly where sub-agents fit in the main workflow
- **Glean Builder Checklist**: AI-generated implementation steps for Glean's agent builder
- **Real-time Recommendations**: Live analysis of branching and looping requirements

## Architecture

### Backend (Python/FastAPI)
- **File**: `main.py`
- **Port**: 5057
- **Features**:
  - OpenAI GPT-4 integration for intelligent analysis
  - Comprehensive Glean Agent Library data
  - AI-powered sub-agent matching
  - RESTful API endpoints

### Frontend (HTML/CSS/JavaScript)
- **Directory**: `web/`
- **Port**: 8080
- **Features**:
  - Modern dark theme UI
  - Interactive agent flow visualization
  - Real-time sub-agent recommendations
  - Responsive design

## Quick Start

### Prerequisites
- Python 3.8+
- OpenAI API key

### Installation

1. **Clone the repository**:
   ```bash
   git clone <your-repo-url>
   cd agent-design-coach
   ```

2. **Set up Python environment**:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   pip install fastapi uvicorn openai pydantic
   ```

3. **Configure OpenAI API**:
   - Set your OpenAI API key as an environment variable:
     ```bash
     export OPENAI_API_KEY="your-actual-openai-api-key-here"
     ```
   - Or create a `.env` file in the project root:
     ```
     OPENAI_API_KEY=your-actual-openai-api-key-here
     ```

4. **Start the backend**:
   ```bash
   python -m uvicorn main:app --reload --port 5057
   ```

5. **Start the frontend** (in a new terminal):
   ```bash
   cd web
   python -m http.server 8080
   ```

6. **Open your browser**:
   - Navigate to `http://127.0.0.1:8080`
   - Enter a problem statement
   - Click "Generate Plan" to see the AI-powered analysis

## Usage

1. **Describe your problem**: Enter a clear description of the workflow you want to automate
2. **Get AI analysis**: The system analyzes domain, complexity, and requirements
3. **Review the flow**: See the recommended agent workflow with visual diagrams
4. **Explore sub-agents**: Discover relevant Glean Agent Library agents that can enhance your design
5. **Follow the checklist**: Use the AI-generated implementation steps for Glean's agent builder

## Example Problem Statements

- "When a customer reports a bug, I need to automatically analyze error logs, find similar past issues, and suggest a fix or escalate to the right team."
- "When I receive a support ticket, I need to automatically generate a follow-up email response and create documentation for our knowledge base."
- "I need to write emails in my boss's voice and create meeting summaries."

## API Endpoints

- `GET /` - Health check
- `POST /evaluate` - Generate agent design from problem statement
- `GET /patterns` - Get available agent patterns

## Glean Agent Library Integration

The system includes comprehensive data from the [Glean Agent Library](https://www.glean.com/agent-library) with 20+ pre-built agents across categories:

- **Content Creation**: Ghostwriter, Prospect outreach email, Support follow-up email
- **Meeting Management**: Meeting recap, Daily meeting action summary, Intelligent reminders
- **Support Operations**: Support documentation, Support ticket next steps, Customer sentiment score
- **Engineering**: Pull request review, Launch documentation, Engineering self-evaluation
- **Sales Operations**: Account snapshot, Deal loss insights
- **IT Operations**: IT help desk
- **Delegation Management**: Delegation tracker

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test thoroughly
5. Submit a pull request

## License

This project is open source and available under the MIT License.

## Support

For issues and questions, please open an issue on GitHub.
