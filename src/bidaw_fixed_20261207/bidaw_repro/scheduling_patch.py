"""Version-checked, process-local adaptation of two vLLM scheduling decisions."""
import ast,inspect,textwrap,hashlib

def install_ready_scheduling(Scheduler):
    source=textwrap.dedent(inspect.getsource(Scheduler.schedule))
    tree=ast.parse(source);function=tree.body[0];function.decorator_list=[]
    changes=0
    class SkipUnfittable(ast.NodeTransformer):
        def visit_If(self,node):
            nonlocal changes
            self.generic_visit(node)
            test=node.test
            if isinstance(test,ast.Compare) and isinstance(test.left,ast.Name) and test.left.id=='new_blocks' and len(test.ops)==1 and isinstance(test.ops[0],ast.Is) and isinstance(test.comparators[0],ast.Constant) and test.comparators[0].value is None and isinstance(node.body[-1],ast.Break) and 'request.has_encoder_inputs' in ast.unparse(node):
                node.body[-1:]=ast.parse('skip_request(request_queue)\ncontinue').body;changes+=1
            return node
    tree=SkipUnfittable().visit(tree)
    if changes!=1:raise RuntimeError(f'Unsupported vLLM schedule: expected one GPU-fit guard, found {changes}')
    # The upstream engine maintains separate queues for KV-holding and other
    # waiters. Bidaw ready priority is the original arrival across both queues.
    class ReadyArrival(ast.NodeTransformer):
        def __init__(self):self.changed=0
        def visit_If(self,node):
            self.generic_visit(node)
            if ast.unparse(node.test)=='not request_queue and self._pause_state == PauseState.UNPAUSED' and len(node.body)==1 and ast.unparse(node.body[0])=='request_queue = self.waiting':
                replacement=ast.parse('''if self._pause_state == PauseState.UNPAUSED and self.waiting:
    if not request_queue or self.waiting.peek_request().arrival_time < request_queue.peek_request().arrival_time:
        request_queue = self.waiting''').body[0]
                self.changed+=1;return replacement
            return node
    ready=ReadyArrival();tree=ready.visit(tree)
    if ready.changed!=1:raise RuntimeError('Unsupported vLLM ready queue selection')
    ast.fix_missing_locations(tree);namespace={}
    exec(compile(tree,'<bidaw-ready-scheduler>','exec'),Scheduler.schedule.__globals__,namespace)
    Scheduler.schedule=namespace['schedule']
    Scheduler._bidaw_schedule_source_sha256=hashlib.sha256(source.encode()).hexdigest()
