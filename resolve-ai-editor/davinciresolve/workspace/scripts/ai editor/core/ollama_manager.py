"""Ollama manager module for handling model pulls and inference requests.

This module manages communication with the Ollama API, including:
- Health checks to verify Ollama server is running
- Pulling required models (gemma3:4b for vision, qwen2.5:7b-instruct-q4_K_M for planning)
- Sending inference requests for vision analysis and edit planning
- Managing model loading/unloading to respect PIPELINE_SEQUENTIAL constraints
- Managing timeouts and retries for CPU-based inference

CPU/RAM Optimization Strategy:
- Only one model loaded at a time (PIPELINE_SEQUENTIAL=True)
- Explicit model unload calls after each inference stage
- Timeout handling for slow CPU inference
- Progress callbacks for long-running operations
"""

import requests
import time
from typing import Optional, Dict, Any, List, Callable
from pathlib import Path

# Import config from parent directory
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
import config
from core.exceptions import OllamaConnectionError, OllamaModelError


class OllamaManager:
    """
    Manages Ollama server communication and model lifecycle.
    
    This class ensures:
    - Ollama server is running and accessible
    - Required models are available (auto-pulls if missing)
    - Inference requests respect sequential execution constraints
    - Proper error handling with user-friendly messages
    """
    
    def __init__(self):
        """Initialize the Ollama manager."""
        self.base_url = config.OLLAMA_BASE_URL
        self.timeout = config.OLLAMA_TIMEOUT_SEC
        self._current_model: Optional[str] = None
    
    def health_check(self) -> bool:
        """
        Check if Ollama server is running and accessible.
        
        Returns:
            True if server is healthy, False otherwise.
            
        Raises:
            OllamaConnectionError: If server is not reachable.
        """
        try:
            response = requests.get(
                f"{self.base_url}/api/tags",
                timeout=10  # Short timeout for health check
            )
            response.raise_for_status()
            return True
        except requests.exceptions.ConnectionError:
            raise OllamaConnectionError(
                "Cannot connect to Ollama server. "
                "Please ensure Ollama is running by executing 'ollama serve' in a terminal. "
                f"Expected server at: {self.base_url}"
            )
        except requests.exceptions.Timeout:
            raise OllamaConnectionError(
                "Ollama server timed out on health check. "
                "The server may be overloaded or starting up. Try again in a few seconds."
            )
        except requests.exceptions.RequestException as e:
            raise OllamaConnectionError(
                f"Failed to connect to Ollama server: {str(e)}. "
                "Please check that Ollama is installed and running."
            )
    
    def list_local_models(self) -> List[str]:
        """
        Get list of models currently available locally.
        
        Returns:
            List of model names (e.g., ['gemma3:4b', 'qwen2.5:7b-instruct-q4_K_M'])
            
        Raises:
            OllamaConnectionError: If server is not reachable.
        """
        try:
            response = requests.get(
                f"{self.base_url}/api/tags",
                timeout=10
            )
            response.raise_for_status()
            data = response.json()
            return [model['name'] for model in data.get('models', [])]
        except Exception as e:
            raise OllamaConnectionError(
                f"Failed to list Ollama models: {str(e)}. "
                "Is the Ollama server running?"
            )
    
    def is_model_available(self, model_name: str) -> bool:
        """
        Check if a specific model is available locally.
        
        Args:
            model_name: Name of the model (e.g., 'gemma3:4b')
            
        Returns:
            True if model is available, False otherwise.
        """
        try:
            local_models = self.list_local_models()
            return model_name in local_models
        except OllamaConnectionError:
            return False
    
    def pull_model(self, model_name: str, progress_callback: Optional[Callable[[str, float], None]] = None) -> bool:
        """
        Pull a model from Ollama's repository.
        
        Args:
            model_name: Name of the model to pull (e.g., 'gemma3:4b')
            progress_callback: Optional callback(status_message, progress_percent)
            
        Returns:
            True if pull succeeded, False otherwise.
            
        Raises:
            OllamaModelError: If pull fails.
        """
        try:
            # Start the pull request
            response = requests.post(
                f"{self.base_url}/api/pull",
                json={"name": model_name},
                stream=True,
                timeout=self.timeout
            )
            response.raise_for_status()
            
            # Process streaming response
            total_progress = 0
            status_messages = []
            
            for line in response.iter_lines():
                if line:
                    import json
                    try:
                        data = json.loads(line.decode('utf-8'))
                        status = data.get('status', '')
                        completed = data.get('completed', 0)
                        total = data.get('total', 0)
                        
                        # Calculate progress
                        if total > 0:
                            progress = (completed / total) * 100
                        else:
                            progress = 0
                        
                        # Build status message
                        if 'message' in data:
                            status_msg = data['message']
                        elif 'status' in data:
                            status_msg = data['status']
                            if completed > 0 and total > 0:
                                status_msg += f" ({progress:.1f}%)"
                        else:
                            status_msg = status
                        
                        status_messages.append(status_msg)
                        
                        # Call progress callback if provided
                        if progress_callback:
                            progress_callback(status_msg, progress)
                            
                    except json.JSONDecodeError:
                        continue
            
            # Final success check
            if progress_callback:
                progress_callback(f"Model {model_name} pulled successfully", 100.0)
            
            return True
            
        except requests.exceptions.Timeout:
            raise OllamaModelError(
                f"Timeout while pulling model {model_name}. "
                "This can happen on slow connections. Try again or check your internet."
            )
        except requests.exceptions.RequestException as e:
            raise OllamaModelError(
                f"Failed to pull model {model_name}: {str(e)}. "
                "Check your internet connection and try again."
            )
    
    def ensure_models_available(self, progress_callback: Optional[Callable[[str, float], None]] = None) -> List[str]:
        """
        Ensure all required models are available, pulling them if necessary.
        
        Args:
            progress_callback: Optional callback(status_message, progress_percent)
            
        Returns:
            List of model names that were pulled (empty if all already available)
            
        Raises:
            OllamaConnectionError: If server is not reachable.
            OllamaModelError: If any model pull fails.
        """
        # First check server health
        self.health_check()
        
        required_models = [
            config.VISION_MODEL_NAME,
            config.PLANNER_MODEL_NAME
        ]
        
        pulled_models = []
        
        for i, model_name in enumerate(required_models):
            if not self.is_model_available(model_name):
                if progress_callback:
                    progress_callback(f"Pulling {model_name}...", 0)
                
                self.pull_model(model_name, progress_callback)
                pulled_models.append(model_name)
            else:
                if progress_callback:
                    progress = ((i + 1) / len(required_models)) * 100
                    progress_callback(f"{model_name} already available", progress)
        
        return pulled_models
    
    def chat_completion(
        self,
        model_name: str,
        messages: List[Dict[str, Any]],
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        progress_callback: Optional[Callable[[str], None]] = None
    ) -> str:
        """
        Send a chat completion request to Ollama.
        
        Args:
            model_name: Model to use (e.g., 'gemma3:4b' or 'qwen2.5:7b-instruct-q4_K_M')
            messages: List of message dicts with 'role' and 'content'
            temperature: Sampling temperature (0.0-2.0)
            max_tokens: Maximum tokens to generate
            progress_callback: Optional callback for status updates
            
        Returns:
            The generated response text.
            
        Raises:
            OllamaConnectionError: If server is not reachable.
            OllamaModelError: If model is not available or request fails.
        """
        # Verify model is available
        if not self.is_model_available(model_name):
            raise OllamaModelError(
                f"Model '{model_name}' is not available. "
                "Run 'ollama pull {model_name}' or call ensure_models_available() first."
            )
        
        # Track current model for sequential execution
        if self._current_model and self._current_model != model_name:
            # Unload previous model first (important for sequential execution)
            self.unload_model(self._current_model)
        
        self._current_model = model_name
        
        try:
            # Prepare request payload
            payload = {
                "model": model_name,
                "messages": messages,
                "stream": False,
                "options": {
                    "temperature": temperature
                }
            }
            
            if max_tokens:
                payload["options"]["num_predict"] = max_tokens
            
            if progress_callback:
                progress_callback(f"Sending request to {model_name}...")
            
            # Send request
            response = requests.post(
                f"{self.base_url}/v1/chat/completions",
                json=payload,
                timeout=self.timeout
            )
            response.raise_for_status()
            
            # Parse response
            result = response.json()
            content = result.get("choices", [{}])[0].get("message", {}).get("content", "")
            
            if not content:
                raise OllamaModelError(
                    f"Empty response from model {model_name}. "
                    "The model may have failed to generate output."
                )
            
            if progress_callback:
                progress_callback(f"Response received from {model_name}")
            
            return content
            
        except requests.exceptions.Timeout:
            raise OllamaModelError(
                f"Timeout waiting for response from {model_name}. "
                "CPU inference can be slow. Consider increasing OLLAMA_TIMEOUT_SEC "
                f"(currently {self.timeout}s) in config.py."
            )
        except requests.exceptions.RequestException as e:
            raise OllamaModelError(
                f"Request to {model_name} failed: {str(e)}. "
                "Check that Ollama is running and the model is available."
            )
    
    def unload_model(self, model_name: Optional[str] = None) -> bool:
        """
        Unload a model from Ollama's memory.
        
        On CPU-only systems with limited RAM, this is critical to free memory
        before loading the next model in the pipeline.
        
        Args:
            model_name: Model to unload. If None, unloads the currently tracked model.
            
        Returns:
            True if unload succeeded, False otherwise.
        """
        target_model = model_name or self._current_model
        
        if not target_model:
            return True  # Nothing to unload
        
        try:
            # Ollama doesn't have a direct unload API, but we can force it by
            # sending a keep_alive=0 parameter to a dummy request
            # Alternatively, we can just clear our tracking and let Ollama's
            # automatic unloading handle it (default is 5 minutes idle)
            
            # For immediate unload, we send a request with keep_alive=0
            response = requests.post(
                f"{self.base_url}/api/generate",
                json={
                    "model": target_model,
                    "prompt": "",
                    "keep_alive": 0
                },
                timeout=10
            )
            
            self._current_model = None
            return response.status_code == 200
            
        except Exception:
            # Non-failure: just clear our tracking
            self._current_model = None
            return False
    
    def unload_all(self) -> bool:
        """
        Unload all models from memory.
        
        Call this between pipeline stages to ensure sequential execution
        and free RAM for the next stage.
        
        Returns:
            True if all unloads succeeded.
        """
        success = self.unload_model(self._current_model)
        self._current_model = None
        return success
    
    def get_model_info(self, model_name: str) -> Dict[str, Any]:
        """
        Get detailed information about a model.
        
        Args:
            model_name: Name of the model
            
        Returns:
            Dict with model details (size, family, parameters, etc.)
            
        Raises:
            OllamaModelError: If model info cannot be retrieved.
        """
        try:
            response = requests.post(
                f"{self.base_url}/api/show",
                json={"name": model_name},
                timeout=10
            )
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            raise OllamaModelError(
                f"Failed to get info for model {model_name}: {str(e)}"
            )


# Module-level singleton instance
_ollama_manager: Optional[OllamaManager] = None


def get_manager() -> OllamaManager:
    """
    Get the singleton OllamaManager instance.
    
    Returns:
        The shared OllamaManager instance.
    """
    global _ollama_manager
    if _ollama_manager is None:
        _ollama_manager = OllamaManager()
    return _ollama_manager


if __name__ == "__main__":
    """
    Manual smoke test for OllamaManager.
    
    Run this to verify:
    1. Ollama server is running
    2. Required models are available
    3. Basic inference works
    """
    import sys
    
    print("=" * 60)
    print("OllamaManager Smoke Test")
    print("=" * 60)
    
    manager = get_manager()
    
    # Test 1: Health check
    print("\n[1/5] Checking Ollama server health...")
    try:
        manager.health_check()
        print("✓ Ollama server is running")
    except OllamaConnectionError as e:
        print(f"✗ Ollama server not reachable: {e}")
        sys.exit(1)
    
    # Test 2: List local models
    print("\n[2/5] Listing local models...")
    local_models = manager.list_local_models()
    if local_models:
        print(f"✓ Found {len(local_models)} local model(s):")
        for model in local_models:
            print(f"  - {model}")
    else:
        print("⚠ No local models found")
    
    # Test 3: Check required models
    print("\n[3/5] Checking required models...")
    required = [config.VISION_MODEL_NAME, config.PLANNER_MODEL_NAME]
    for model in required:
        available = manager.is_model_available(model)
        status = "✓" if available else "✗"
        print(f"  {status} {model}: {'available' if available else 'MISSING'}")
    
    # Test 4: Auto-pull missing models (optional)
    print("\n[4/5] Ensuring required models are available...")
    print("(This may take several minutes if models need to be downloaded)")
    
    def print_progress(msg: str, percent: float):
        print(f"  [{percent:5.1f}%] {msg}")
    
    try:
        pulled = manager.ensure_models_available(progress_callback=print_progress)
        if pulled:
            print(f"✓ Pulled {len(pulled)} model(s): {', '.join(pulled)}")
        else:
            print("✓ All required models already available")
    except OllamaModelError as e:
        print(f"⚠ Model pull skipped: {e}")
        print("  You can pull models manually later with:")
        print(f"    ollama pull {config.VISION_MODEL_NAME}")
        print(f"    ollama pull {config.PLANNER_MODEL_NAME}")
    
    # Test 5: Simple inference test
    print("\n[5/5] Testing inference with planner model...")
    test_messages = [
        {"role": "user", "content": "Respond with only the word OK"}
    ]
    
    try:
        response = manager.chat_completion(
            model_name=config.PLANNER_MODEL_NAME,
            messages=test_messages,
            temperature=0.1,
            max_tokens=10,
            progress_callback=lambda msg: print(f"  {msg}")
        )
        print(f"✓ Response received: '{response.strip()}'")
        
        # Unload model after test
        manager.unload_all()
        print("✓ Model unloaded successfully")
        
    except OllamaModelError as e:
        print(f"✗ Inference test failed: {e}")
        print("  Make sure the model is fully pulled and try again.")
    
    print("\n" + "=" * 60)
    print("Smoke test complete!")
    print("=" * 60)
