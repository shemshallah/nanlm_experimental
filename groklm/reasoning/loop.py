"""General tool-use loop for groklm.

The loop routes a question to a tool (calculator, Python, retrieval), executes it,
and asks the language model to explain the result.  The tool observation is the
ground truth; the model's text is the explanation, not the computation.

Protocol (model-driven mode): the model may emit
    <calc>EXPR</calc>  <py>CODE</py>  <search>QUERY</search>
and the loop appends an `Observation:` line.  The default `run()` uses the
deterministic router, which is what a 110M base LM needs.
"""
import ast
import operator
import re
import subprocess
import sys


class Tool:
    name = 'tool'

    def run(self, arg):
        raise NotImplementedError


class Calculator(Tool):
    name = 'calc'
    _ops = {
        ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod, ast.Pow: operator.pow,
        ast.USub: operator.neg, ast.UAdd: operator.pos,
    }

    def _eval(self, node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in self._ops:
            return self._ops[type(node.op)](self._eval(node.left), self._eval(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in self._ops:
            return self._ops[type(node.op)](self._eval(node.operand))
        raise ValueError('unsupported expression')

    def run(self, expr):
        try:
            val = self._eval(ast.parse(expr.strip(), mode='eval').body)
            return str(val)
        except Exception as e:
            return f'error: {e}'


class PythonTool(Tool):
    name = 'python'

    def run(self, code):
        try:
            r = subprocess.run([sys.executable, '-I', '-c', code],
                               capture_output=True, text=True, timeout=5)
            out = (r.stdout or r.stderr).strip()
            return out[-500:]
        except subprocess.TimeoutExpired:
            return 'timeout'


STOP = {'what', 'is', 'the', 'of', 'in', 'a', 'an', 'to', 'at', 'for', 'and', 'or',
        'how', 'many', 'much', 'who', 'which', 'when', 'where', 'why', 'does', 'do',
        'did', 'was', 'were', 'be', 'are', 'it', 'its', 'on', 'by', 'with', 'from',
        'that', 'this', 'as', 'into', 'than', 'then', 'there', 'their', 'they'}


class Retriever(Tool):
    name = 'search'

    def __init__(self, passages):
        self.passages = list(passages)
        self.toks = [self._tok(p) for p in self.passages]
        self.df = {}
        for ts in self.toks:
            for t in set(ts):
                self.df[t] = self.df.get(t, 0) + 1
        self.avgdl = sum(len(t) for t in self.toks) / max(len(self.toks), 1)

    @staticmethod
    def _tok(s):
        return [t for t in re.findall(r'[a-z0-9]+', s.lower()) if t not in STOP]

    def run(self, query):
        q = self._tok(query)
        best, best_score = None, -1.0
        for p, ts in zip(self.passages, self.toks):
            score = 0.0
            for t in q:
                if t not in self.df:
                    continue
                tf = ts.count(t)
                idf = __import__('math').log((len(self.toks) + 1) / (self.df[t] + 0.5))
                score += idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * len(ts) / self.avgdl))
            if score > best_score:
                best, best_score = p, score
        return best if best is not None else 'no result'


class ReasoningLoop:
    def __init__(self, retriever=None, generator=None):
        self.tools = {'calc': Calculator(), 'python': PythonTool()}
        if retriever is not None:
            self.tools['search'] = retriever
        self.generator = generator

    @staticmethod
    def _parses(expr):
        try:
            ast.parse(expr, mode='eval')
            return True
        except SyntaxError:
            return False

    def route(self, question):
        q = question.strip()
        m = re.search(r'(?:python|code)\s*:\s*(.+)$', q, re.I | re.S)
        if m and 'python' in self.tools:
            return 'python', m.group(1).strip()
        m = re.search(r'(?:what is|calculate|compute|evaluate)\s+(.+)$', q, re.I)
        if m:
            expr = m.group(1).strip().rstrip('?. ')
            if re.search(r'[+\-*/]', expr) and re.search(r'\d', expr) and self._parses(expr):
                return 'calc', expr
        m = re.search(r'(\(?-?\d[\d\s+\-*/().]*\)?)', q)
        if m and re.search(r'[+\-*/]', m.group(1)) and self._parses(m.group(1).strip()):
            return 'calc', m.group(1).strip()
        if 'search' in self.tools:
            return 'search', q
        return None, None

    def run(self, question):
        tool, arg = self.route(question)
        if tool is None:
            text = self.generator(question) if self.generator else ''
            return text, None
        obs = self.tools[tool].run(arg)
        if self.generator:
            prompt = f'Question: {question}\nThe {tool} result is: {obs}\nExplain briefly:'
            text = self.generator(prompt)
        else:
            text = obs
        return text, obs

    def run_model(self, question, max_steps=3):
        """Model-driven mode: the LM emits tool tags; the loop executes them."""
        prompt = (f'Question: {question}\n'
                  'You can call <calc>EXPR</calc>, <py>CODE</py>, <search>QUERY</search>.\n')
        for _ in range(max_steps):
            out = self.generator(prompt) if self.generator else ''
            m = re.search(r'<(calc|py|search)>(.*?)</\1>', out, re.S)
            if not m:
                return out
            name = {'calc': 'calc', 'py': 'python', 'search': 'search'}[m.group(1)]
            obs = self.tools[name].run(m.group(2)) if name in self.tools else 'no tool'
            prompt += out + f'\nObservation: {obs}\n'
        return prompt


if __name__ == '__main__':
    ap = __import__('argparse').ArgumentParser()
    ap.add_argument('--question', required=True)
    ap.add_argument('--passages', default=None)
    a = ap.parse_args()
    passages = [l.strip() for l in open(a.passages)] if a.passages else []
    loop = ReasoningLoop(Retriever(passages) if passages else None, None)
    text, obs = loop.run(a.question)
    print('tool observation:', obs)
    print('answer:', text)
