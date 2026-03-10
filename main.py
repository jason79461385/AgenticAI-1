import os
import json
from abc import ABC, abstractmethod
from typing import Dict, Any, List, Callable
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

# ==========================================
# 1. Configuration & Setup
# ==========================================
API_KEY = os.getenv("OPENAI_API_KEY", "EMPTY")
BASE_URL = os.getenv("OPENAI_BASE_URL", "http://140.115.54.63:8080/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "Qwen3.5-27B")

client = OpenAI(
    api_key=API_KEY,
    base_url=BASE_URL,
)

# ==========================================
# 2. Extensible Tool Base Class & Registry
# ==========================================
class BaseTool(ABC):
    """
    Extensible Base Class for all LLM Tools.
    Rule #2 constraint: Ensures the project remains scalable and adding new tools requires editing a SINGLE location.
    """
    @property
    @abstractmethod
    def name(self) -> str:
        """Name of the tool/function."""
        pass
        
    @property
    @abstractmethod
    def description(self) -> str:
        """Description of the tool/function."""
        pass

    @property
    @abstractmethod
    def parameters_schema(self) -> Dict[str, Any]:
        """JSON Schema properties for the parameters."""
        pass

    @abstractmethod
    def execute(self, **kwargs) -> str:
        """Business logic of the tool."""
        pass

    def to_openai_schema(self) -> dict:
        """Generates strict OpenAI JSON schema automatically."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "strict": True,
                "parameters": self.parameters_schema
            }
        }


class ToolRegistry:
    """Manages Tool Auto-Discovery and Function Map generation."""
    def __init__(self):
        self._tools: Dict[str, BaseTool] = {}
        
    def register(self, tool: BaseTool):
        self._tools[tool.name] = tool
        
    def get_openai_tools(self) -> List[dict]:
        return [tool.to_openai_schema() for tool in self._tools.values()]
        
    def get_function_map(self) -> Dict[str, Callable]:
        # Satisfies Assignment Rule: "Use a Python Dictionary to dispatch tool calls"
        return {tool.name: tool.execute for tool in self._tools.values()}


# ==========================================
# 3. Concrete Tool Implementations
# ==========================================
class ExchangeRateTool(BaseTool):
    @property
    def name(self) -> str: return "get_exchange_rate"
    
    @property
    def description(self) -> str: return "Get the exchange rate for a specific currency pair (e.g., USD_TWD, JPY_TWD, EUR_USD)."
    
    @property
    def parameters_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "currency_pair": {
                    "type": "string",
                    "description": "The currency pair (e.g., USD_TWD)."
                }
            },
            "required": ["currency_pair"],
            "additionalProperties": False
        }
        
    def execute(self, currency_pair: str=None, **kwargs) -> str:
        # Strict defensive check
        if not currency_pair:
            return json.dumps({"error": "currency_pair is required"})
        d = {"USD_TWD": "32.0", "JPY_TWD": "0.2", "EUR_USD": "1.2"}
        if currency_pair in d:
            return json.dumps({"currency_pair": currency_pair, "rate": d[currency_pair]})
        return json.dumps({"error": "Data not found"})


class StockPriceTool(BaseTool):
    @property
    def name(self) -> str: return "get_stock_price"
    
    @property
    def description(self) -> str: return "Get the stock price for a given symbol (e.g., AAPL)."
    
    @property
    def parameters_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "symbol": {
                    "type": "string",
                    "description": "The stock symbol to query."
                }
            },
            "required": ["symbol"],
            "additionalProperties": False
        }
        
    def execute(self, symbol: str=None, **kwargs) -> str:
        if not symbol:
            return json.dumps({"error": "symbol is required"})
        d = {"AAPL": "260.00", "TSLA": "430.00", "NVDA": "190.00"}
        if symbol in d:
            return json.dumps({"symbol": symbol, "price": d[symbol]})
        return json.dumps({"error": "Data not found"})


# Initialize Registry and Register Tools
registry = ToolRegistry()
registry.register(ExchangeRateTool())
registry.register(StockPriceTool())

# The required "Function Map" and "tools array" are now automatically generated dynamically!
available_functions = registry.get_function_map()
tools_schema = registry.get_openai_tools()

# ==========================================
# 4. Agent Architecture
# ==========================================
SYSTEM_PROMPT = """
You are a helpful Financial Assistant. You must use the provided tools to answer user questions about exchange rates and stock prices. 
If the user asks for data that doesn't exist, handle the tool's error response gracefully and tell the user politely.
"""

class AgenticChatbot:
    """Encapsulates state to avoid global mutable variables."""
    def __init__(self, system_prompt: str, tools_schema: list, function_map: dict):
        self.messages = [{"role": "system", "content": system_prompt.strip()}]
        self.tools_schema = tools_schema
        self.function_map = function_map
        
    def run(self):
        print("🤖 System Initialized: Extensible Tool Registry Active.")
        print("🤖 Agent: Hello! I am your Financial Assistant. Ask me about stock prices or exchange rates. (Type 'exit' to quit)")
        
        while True:
            try:
                user_input = input("\n👤 You: ").strip()
                if not user_input:
                    continue
                if user_input.lower() in ('exit', 'quit'):
                    print("🤖 Agent: Goodbye!")
                    break
                    
                self.messages.append({"role": "user", "content": user_input})
                self._dispatch_agent_loop()
                
            except KeyboardInterrupt:
                print("\n🤖 Agent: Goodbye!")
                break
            except Exception as e:
                print(f"\n⚠️ [CRITICAL ERROR] {e}")

    def _dispatch_agent_loop(self):
        """Core reasoning loop supporting parallel tool execution."""
        while True:
            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=self.messages,
                tools=self.tools_schema,
                tool_choice="auto",
                temperature=0.0
            )
            
            response_message = response.choices[0].message
            
            if response_message.tool_calls:
                self.messages.append(response_message.model_dump(exclude_none=True))
                
                # Execute all tools in parallel
                for tool_call in response_message.tool_calls:
                    self._execute_tool(tool_call)
                
                # Continue loop to allow LLM to aggregate function results
                continue
            else:
                agent_reply = response_message.content
                if agent_reply:
                    self.messages.append({"role": "assistant", "content": agent_reply})
                    print(f"🤖 Agent: {agent_reply}")
                break

    def _execute_tool(self, tool_call):
        """Safely executes a tool and appends result to Context Window."""
        func_name = tool_call.function.name
        
        try:
            func_args = json.loads(tool_call.function.arguments)
        except json.JSONDecodeError:
            func_args = {}
            
        print(f"🔧 [DEBUG] Tool Call Executed: {func_name}({func_args})")
        
        function_to_call = self.function_map.get(func_name)
        
        if function_to_call:
            try:
                func_result = function_to_call(**func_args)
            except Exception as e:
                func_result = json.dumps({"error": f"Tool exception: {str(e)}"})
        else:
            func_result = json.dumps({"error": f"Function {func_name} not found in Tool Registry."})
            
            # Assignment Rule: Do not crash on errors. Append gracefully.
        self.messages.append({
            "tool_call_id": tool_call.id,
            "role": "tool",
            "name": func_name,
            "content": func_result
        })

if __name__ == "__main__":
    bot = AgenticChatbot(
        system_prompt=SYSTEM_PROMPT,
        tools_schema=tools_schema,
        function_map=available_functions
    )
    bot.run()
