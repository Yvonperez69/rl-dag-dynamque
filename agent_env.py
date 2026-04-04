"""Env pour le dag dynamique avec RL."""
import os
import py_compile
import json
import numpy as np
from typing import Any, Dict, List
import sys
from pathlib import Path
import shutil

from sympy import beta
from llm_manager import LLMManager
from dataset import PROMPT_TO_TASK, TaskSpec
import re
import subprocess


class AgentEnv:
    def __init__(
        self,
        llm_manager: LLMManager,
        max_steps: int = 50,
        workdir: str = "training",
        compute_rewards: bool = True,
    ):

        self.llm = llm_manager
        self.max_steps = max_steps
        self.compute_rewards = compute_rewards

        #context minimal pour les agents
        self.task_description = None
        self.task_spec: TaskSpec | None = None
        self.workdir = workdir
        self.hist = []

        # trajectoire RL
        self.actions = []
        self.rewards = []
        self.current_quality_score = 0.0
        self.nb_test = 0 # 1 si le test réussi et 0 sinon
        self.steps = 0
        self.done = False
        self.nb_tester_calls = 0
        self.nb_dev_calls = 0
        self.nb_analyst_calls = 0
        self.nb_reviewer_calls = 0
        self.last_public_test_ratio = 0.0
        self.last_hidden_test_ratio = 0.0
        self.last_syntax_ok = False
        self.last_visible_test_count = 0

        self.act_dim =  5 # appeler Analyst, appeler Dev, appeler Reviewer, appeler tester, terminer l'épisode
        self.obs_dim = 5 # state, action, reward, nombre de steps, done

    def reset(self, task_description: str | TaskSpec):
        if isinstance(task_description, TaskSpec):
            self.task_spec = task_description
            self.task_description = task_description.prompt
        elif isinstance(task_description, str):
            self.task_spec = PROMPT_TO_TASK.get(task_description)
            self.task_description = task_description
        else:
            raise TypeError("task_description must be a string or TaskSpec")

        self._prepare_workspace()
        self.hist = []
        self.actions = []
        self.rewards = []
        self.nb_test = 0
        self.nb_dev_calls = 0
        self.nb_analyst_calls = 0
        self.nb_reviewer_calls = 0
        self.nb_tester_calls = 0
        self.steps = 0
        self.current_quality_score = 0.0
        self.done = False
        self.last_public_test_ratio = 0.0
        self.last_hidden_test_ratio = 0.0
        self.last_syntax_ok = False
        self.last_visible_test_count = self._count_workspace_test_files(self.workdir)
        return self._get_observation()
    
    def _list_workspace_files(self,workspace_dir: str) -> List[str]:
    
        if not os.path.exists(workspace_dir):
            return []
        out: List[str] = []
        for root, _, files in os.walk(workspace_dir):
            rel_root = os.path.relpath(root, workspace_dir)
            if "__pycache__" in rel_root.split(os.sep):
                continue
            for name in files:
                if name.endswith(".pyc"):
                    continue
                abs_path = os.path.join(root, name)
                rel_path = os.path.relpath(abs_path, workspace_dir)
                out.append(rel_path)
        out.sort()
        return out

    def _prepare_workspace(self) -> None:
        workspace_path = Path(self.workdir)
        workspace_path.mkdir(parents=True, exist_ok=True)

        for entry in workspace_path.iterdir():
            if entry.is_dir():
                shutil.rmtree(entry)
            else:
                entry.unlink()

        if self.task_spec is not None:
            self._write_workspace_files(self.task_spec.starter_files, self.workdir)

    def _write_workspace_files(self, files: Dict[str, str], workspace_dir: str) -> None:
        for rel_path, content in files.items():
            full_path = os.path.join(workspace_dir, rel_path)
            os.makedirs(os.path.dirname(full_path), exist_ok=True)
            with open(full_path, "w", encoding="utf-8") as handle:
                handle.write(content)

    def _workspace_snapshot(
        self,
        workspace_dir: str,
        *,
        max_files: int = 12,
        max_chars_per_file: int = 4000,
    ) -> Dict[str, str]:
        snapshot: Dict[str, str] = {}
        text_suffixes = {".py", ".txt", ".md", ".json", ".csv", ".yaml", ".yml"}

        for rel_path in self._list_workspace_files(workspace_dir)[:max_files]:
            if Path(rel_path).suffix.lower() not in text_suffixes:
                continue

            abs_path = os.path.join(workspace_dir, rel_path)
            try:
                with open(abs_path, "r", encoding="utf-8") as handle:
                    content = handle.read(max_chars_per_file + 1)
            except (OSError, UnicodeDecodeError):
                continue

            if len(content) > max_chars_per_file:
                content = content[:max_chars_per_file] + "\n# ... truncated ..."
            snapshot[rel_path] = content

        return snapshot

    def _count_workspace_test_files(self, workspace_dir: str) -> int:
        workdir_path = Path(workspace_dir)
        if not workdir_path.exists():
            return 0

        count = 0
        for path in workdir_path.rglob("*.py"):
            parts = path.relative_to(workdir_path).parts
            if "__pycache__" in parts:
                continue
            if path.name.startswith("test_") or path.name.endswith("_test.py"):
                count += 1
        return count

    def build_context(self, hist, workspace_dir):
        """
        Construit le contexte minimal pour faire appel à un agent.

        Paramètres
        - historique 
        - workspace_dir: dossier où le code est généré (pour snapshot fichiers)

        Retour
        - dict context: {task, hist, workspace_dir, workspace_files, ...}
        """
 
        context = {
            "task": self.task_description,
            "hist": hist[-3:] if len(hist) >= 3 else hist,
            "workspace_dir": workspace_dir,
            "workspace_files": self._list_workspace_files(workspace_dir),
            "workspace_snapshot": self._workspace_snapshot(workspace_dir),

        }
        if self.task_spec is not None:
            context.update({
                "task_id": self.task_spec.id,
                "task_family": self.task_spec.family,
                "task_mode": self.task_spec.mode,
                "task_difficulty": self.task_spec.difficulty,
                "public_tests": list(self.task_spec.public_tests),
                "expected_entrypoint": self.task_spec.expected_entrypoint,
            })
        return context

    def _run_inline_test(self, snippet: str, workdir: str, timeout_sec: int) -> bool:
        try:
            result = subprocess.run(
                [sys.executable, "-c", snippet],
                cwd=workdir,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
            return result.returncode == 0
        except subprocess.TimeoutExpired:
            return False

    def _evaluate_task_spec(self, workspace_dir: str) -> Dict[str, float]:
        syntax_ok = self.check_syntax(workspace_dir)
        public_passed = 0
        public_total = 0
        hidden_passed = 0
        hidden_total = 0

        if syntax_ok and self.task_spec is not None:
            public_total = len(self.task_spec.public_tests)
            hidden_total = len(self.task_spec.hidden_tests)

            for snippet in self.task_spec.public_tests:
                public_passed += int(self._run_inline_test(snippet, workspace_dir, self.task_spec.timeout_sec))
            for snippet in self.task_spec.hidden_tests:
                hidden_passed += int(self._run_inline_test(snippet, workspace_dir, self.task_spec.timeout_sec))

        public_ratio = public_passed / public_total if public_total else 0.0
        hidden_ratio = hidden_passed / hidden_total if hidden_total else 0.0
        visible_test_count = self._count_workspace_test_files(workspace_dir)

        return {
            "syntax_ok": float(syntax_ok),
            "public_ratio": public_ratio,
            "hidden_ratio": hidden_ratio,
            "visible_test_count": float(visible_test_count),
        }
    
    def apply_output(self, output: Any, workspace_dir: str, preferred_path: str | None = None) -> List[str]:
        """
        Écrit sur disque les sorties LLM.
        Supporte:
        - dict au format {"files": {"path": "content", ...}}
        - str (code brut) -> écrit dans un fichier cible heuristique
        """
        written: List[str] = []

        # 1) Si c'est un dict avec "files", comportement existant
        if isinstance(output, dict):
            files = output.get("files", {})
            if isinstance(files, dict):
                for rel_path, content in files.items():
                    if not isinstance(rel_path, str) or not isinstance(content, str):
                        continue
                    # sécurité minimale
                    if rel_path.startswith("/") or rel_path.startswith("\\"):
                        continue
                    if ".." in rel_path.replace("\\", "/").split("/"):
                        continue

                    full_path = os.path.join(workspace_dir, rel_path)
                    os.makedirs(os.path.dirname(full_path), exist_ok=True)
                    with open(full_path, "w", encoding="utf-8") as f:
                        f.write(content)
                    written.append(rel_path)
                return written

            # Si le dict ressemble à du JSON brut dans un champ "raw"
            raw = output.get("raw")
            if isinstance(raw, str):
                output = raw

        # 2) Si c'est une string (sortie brute des call_*)
        if isinstance(output, str):
            content = output.strip()
            if content == "":
                return written

            # Tentative JSON (compatibilité avec d'autres appels LLM)
            if content.startswith("{") and "\"files\"" in content:
                try:
                    parsed = json.loads(content)
                except json.JSONDecodeError:
                    parsed = None
                if isinstance(parsed, dict) and isinstance(parsed.get("files"), dict):
                    return self.apply_output(parsed, workspace_dir)

            # Heuristique de fichier cible: si un seul .py existe, on l'écrase
            workspace_files = self._list_workspace_files(workspace_dir)
            py_files = [p for p in workspace_files if p.endswith(".py")]

            if preferred_path is not None:
                target_rel = preferred_path
            elif len(py_files) == 1:
                target_rel = py_files[0]
            elif "main.py" in workspace_files:
                target_rel = "main.py"
            elif "src/main.py" in workspace_files:
                target_rel = "src/main.py"
            else:
                # fallback sûr pour éviter d'écraser un fichier existant
                base = "llm_output.py"
                target_rel = base
                if target_rel in workspace_files:
                    i = 1
                    while f"llm_output_{i}.py" in workspace_files:
                        i += 1
                    target_rel = f"llm_output_{i}.py"

            full_path = os.path.join(workspace_dir, target_rel)
            os.makedirs(os.path.dirname(full_path), exist_ok=True)
            with open(full_path, "w", encoding="utf-8") as f:
                f.write(content)
            written.append(target_rel)

        return written

    def extract_score_from_llm(self, output: str) -> float:
        try:
            # 1️⃣ Extraire le bloc JSON entre accolades
            match = re.search(r"\{.*?\}", output, re.DOTALL)
            if not match:
                return 0.0
            
            json_str = match.group()
            
            # 2️⃣ Parser le JSON
            parsed = json.loads(json_str)
            
            return float(parsed.get("score", 0.0))
        
        except Exception:
            return 0.0

    def check_syntax(self, folder):
        try:
            for root, _, files in os.walk(folder):
                for f in files:
                    if f.endswith(".py"):
                        path = os.path.join(root, f)
                        py_compile.compile(path, doraise=True)
            return True
        except py_compile.PyCompileError:
            return False

        
    def run_tests(self, workdir):
        workdir_path = Path(workdir)
        if not workdir_path.exists():
            return False

        # 1) Run every discovered pytest file (Windows-safe: python -m pytest)
        test_files = sorted(
            [str(p.relative_to(workdir_path)) for p in workdir_path.rglob("test_*.py")]
            + [str(p.relative_to(workdir_path)) for p in workdir_path.rglob("*_test.py")]
        )
        # Deduplicate while preserving order
        test_files = list(dict.fromkeys(test_files))

        if test_files:
            result = subprocess.run(
                [sys.executable, "-m", "pytest", "-q", *test_files],
                cwd=workdir,
                capture_output=True,
                text=True,
            )
            return result.returncode == 0

        # 2) Fallback: run a likely entry script if no tests are present
        candidates = ["main.py", "solution.py", "app.py"]
        for name in candidates:
            path = workdir_path / name
            if path.exists():
                result = subprocess.run(
                    [sys.executable, str(path)],
                    cwd=workdir,
                    capture_output=True,
                    text=True,
                )
                return result.returncode == 0

        # 3) Last fallback: if exactly one Python file exists, run it
        py_files = sorted(workdir_path.rglob("*.py"))
        if len(py_files) == 1:
            result = subprocess.run(
                [sys.executable, str(py_files[0])],
                cwd=workdir,
                capture_output=True,
                text=True,
            )
            return result.returncode == 0

        return False



    def compute_reward(self, context, *, terminal: bool = False):
        reward = 0.1 # reward de base 

        workspace_dir = context.get("workspace_dir")

        if self.task_spec is not None:
            metrics = self._evaluate_task_spec(workspace_dir)
            syntax_ok = bool(metrics["syntax_ok"])
            public_ratio = metrics["public_ratio"]
            hidden_ratio = metrics["hidden_ratio"]
            visible_test_count = int(metrics["visible_test_count"])

            reward -= 0.01 # step penalty
            if syntax_ok and not self.last_syntax_ok:
                reward += 0.5

            reward += 1.5 * (public_ratio - self.last_public_test_ratio)
            reward += 3.0 * (hidden_ratio - self.last_hidden_test_ratio)

            if visible_test_count > self.last_visible_test_count:
                reward += 0.1 * (visible_test_count - self.last_visible_test_count)

            if terminal:
                if syntax_ok and hidden_ratio == 1.0:
                    reward += 2.0
                else:
                    reward -= 1.0

            quality_ratio = 0.2 * float(syntax_ok) + 0.3 * public_ratio + 0.5 * hidden_ratio
            self.current_quality_score = 10.0 * quality_ratio
            self.nb_test = 1 if hidden_ratio == 1.0 else 0
            self.last_syntax_ok = syntax_ok
            self.last_public_test_ratio = public_ratio
            self.last_hidden_test_ratio = hidden_ratio
            self.last_visible_test_count = visible_test_count
            return reward

        # Reward basé sur l'EXECUTION : nb_test passé, temps d'éxécution, compilation
        reward_execution = 0.0
        if self.check_syntax(workspace_dir) :
            reward_execution += 1.0
            if self.nb_tester_calls > 0 :
                self.nb_test = 1 if self.run_tests(workspace_dir) else 0
                reward_execution += self.nb_test

        # temps d'exec

        reward += reward_execution

        reward -= 0.1 # step penalty

        # appel au llm juge
        prev_q = self.current_quality_score
        reward_llm = self.extract_score_from_llm(self.llm.call_judge(context))
        reward += (reward_llm - prev_q)/10 #On normalise la reward
        if terminal:
            reward += 1.0 if reward_llm >= 8.0 else -0.5
        self.current_quality_score  = reward_llm
        return reward

    def step(self, action):
        
        reward = 0.0

        if self.done:
            return self._get_observation(), reward, True

        if action == 4:
            # On termine et on score l'état actuel

            self.steps += 1
            self.done = True

            if self.compute_rewards:
                reward_context = self.build_context(self.hist, self.workdir)
                reward = self.compute_reward(reward_context, terminal=True)

            return self._get_observation(), reward, self.done


        if action == 0: # ANALYSTE
            context = self.build_context(self.hist, self.workdir)
            out = self.llm.call_analyst(context)
            #on tiens un historique pour donner la sortie de l'analyste au développeur/reviewer
            self.hist.append({"action": action, "output": out})
            self.nb_analyst_calls += 1
            
        elif action == 1: # DEVELOPER
            context = self.build_context(self.hist, self.workdir)
            out = self.llm.call_developer(context)

            self.hist.append({"action": action, "output": out})

            written = self.apply_output(out, self.workdir)

            self.nb_dev_calls += 1

        elif action == 2: #REVIEWER
            context = self.build_context(self.hist, self.workdir)
            out = self.llm.call_reviewer(context)

            self.hist.append({"action": action, "output": out})

            written =  self.apply_output(out, self.workdir)

            self.nb_reviewer_calls += 1
        
        elif action == 3: # TESTER
            context = self.build_context(self.hist, self.workdir)
            out = self.llm.call_tester(context)

            self.hist.append({"action": action, "output": out})

            written =  self.apply_output(out, self.workdir, preferred_path="test_solution.py")

            self.nb_tester_calls += 1

        else:
            raise ValueError(f"Unknown action: {action}")

        #On calcul la reward

        self.steps += 1
        if self.steps >= self.max_steps:
            self.done = True

        if self.compute_rewards:
            reward_context = self.build_context(self.hist, self.workdir)
            reward = self.compute_reward(reward_context, terminal=self.done)
        
        return self._get_observation(), reward, self.done
        

    def _get_observation(self):
        return np.array([
            self.steps / self.max_steps,
            self.nb_dev_calls / 10,
            self.nb_analyst_calls / 10,
            self.nb_reviewer_calls / 10,
            self.current_quality_score
        ], dtype=np.float32)
