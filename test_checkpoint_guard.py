from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import checkpoint_guard as g

BASE=Path(__file__).parent
def read(name):return json.loads((BASE/'examples'/f'{name}.json').read_text())
def codes(result):return [d.code for d in result]

class GuardTests(unittest.TestCase):
    def setUp(self):
        self.a=read('before')
        self.b=read('equivalent')
        self.c=read('swapped')

    def test_empty_history(self):self.invalid([], "EMPTY_HISTORY")
    def test_equivalent_ids_and_order(self):self.assertEqual(g.compare(self.a,self.b),[])
    def test_valid_but_wrong_bindings(self):
        self.assertTrue(g.normalize(self.a))
        self.assertTrue(g.normalize(self.c))
        diffs=g.compare(self.a,self.c)
        self.assertEqual(codes(diffs),['BOUND_RESULT_CHANGED']*2)
        self.assertEqual(diffs[0].path,'messages[2]')
        self.assertEqual(diffs[0].candidate_path,'messages[3]')

    def invalid(self,v,code,fmt='openai'):
        with self.assertRaises(g.Invalid) as cm:g.normalize(v,fmt)
        self.assertEqual(cm.exception.code,code)

    def test_missing_result(self):
        self.b['messages'].pop(2);self.invalid(self.b,'INCOMPLETE_BATCH')
    def test_unknown_result(self):
        self.b['messages'][2]['tool_call_id']='unknown';self.invalid(self.b,'UNKNOWN_RESULT_ID')
    def test_duplicate_result(self):
        self.b['messages'].insert(2,deepcopy(self.b['messages'][2]));self.invalid(self.b,'DUPLICATE_RESULT_ID')
    def test_duplicate_call(self):
        self.b['messages'][1]['tool_calls'][1]['id']='north2';self.invalid(self.b,'DUPLICATE_CALL_ID')
    def test_incomplete_tail(self):
        self.b['messages']=self.b['messages'][:2];self.invalid(self.b,'INCOMPLETE_BATCH')
    def test_orphan_result(self):
        self.b['messages'].pop(1);self.invalid(self.b,'ORPHAN_RESULT')
    def test_result_content_arrays_unsupported(self):
        self.b['messages'][2]['content']=[{'type':'text','text':'clear'}];self.invalid(self.b,'STRING_REQUIRED')
    def test_unknown_field(self):
        self.b['messages'][1]['reasoning_content']='ignored?';self.invalid(self.b,'UNSUPPORTED_FIELD')
    def test_text_change(self):
        self.b['messages'][-1]['content']='Changed';self.assertEqual(codes(g.compare(self.a,self.b)),['TEXT_CHANGED'])
    def test_call_order_is_not_ignored(self):
        self.b['messages'][1]['tool_calls'].reverse()
        self.assertIn('ARGUMENTS_CHANGED',codes(g.compare(self.a,self.b)))
    def test_assistant_text_in_batch(self):
        self.b['messages'][1]['content']='a note';self.assertEqual(codes(g.compare(self.a,self.b)),['BATCH_TEXT_CHANGED'])
    def test_argument_json_object_order(self):
        self.a['messages'][1]['tool_calls'][0]['function']['arguments']='{"region":"north","n":1}'
        self.b['messages'][1]['tool_calls'][0]['function']['arguments']='{ "n": 1.0, "region": "north" }'
        self.assertEqual(g.compare(self.a,self.b),[])
    def test_boolean_not_number(self):
        for v,d in [(self.a,'false'),(self.b,'0')]:v['messages'][1]['tool_calls'][0]['function']['arguments']='{"x":'+d+'}'
        self.assertEqual(codes(g.compare(self.a,self.b)),['ARGUMENTS_CHANGED'])
    def test_decimal_precision(self):
        for v,d in [(self.a,'0.123456789012345678901'),(self.b,'0.123456789012345678902')]:v['messages'][1]['tool_calls'][0]['function']['arguments']='{"x":'+d+'}'
        self.assertEqual(codes(g.compare(self.a,self.b)),['ARGUMENTS_CHANGED'])
    def test_duplicate_argument_keys(self):
        self.b['messages'][1]['tool_calls'][0]['function']['arguments']='{"x":1,"x":2}'
        self.invalid(self.b,'DUPLICATE_JSON_KEY')
    def test_malformed_argument(self):
        self.b['messages'][1]['tool_calls'][0]['function']['arguments']='{"x"'
        self.invalid(self.b,'MALFORMED_JSON')
    def test_nonfinite_json(self):
        self.b['messages'][1]['tool_calls'][0]['function']['arguments']='{"x":NaN}'
        self.invalid(self.b,'NONFINITE_NUMBER')
    def test_multiple_batches(self):
        extra=deepcopy(self.a['messages'][1:4])
        for x in extra[0]['tool_calls']:x['id']+='-next'
        for x in extra[1:]:x['tool_call_id']+='-next'
        self.a['messages'].extend(extra);self.b['messages'].extend(deepcopy(extra))
        self.assertEqual(g.compare(self.a,self.b),[])
        self.b['messages'][-1]['content']='changed'
        self.assertEqual(codes(g.compare(self.a,self.b)),['BOUND_RESULT_CHANGED'])
    def test_id_reuse_across_batches(self):
        self.a['messages'].extend(deepcopy(self.a['messages'][1:4]))
        self.invalid(self.a,'DUPLICATE_CALL_ID')
    def test_unsupported_format(self):
        self.invalid(self.a,'UNSUPPORTED_FORMAT','other')
    def test_anthropic_equivalent(self):self.assertEqual(g.compare(read('anthropic-before'),read('anthropic-equivalent'),'anthropic'),[])
    def test_anthropic_swapped(self):
        self.assertEqual(codes(g.compare(read('anthropic-before'),read('anthropic-swapped'),'anthropic')),['BOUND_RESULT_CHANGED']*2)
    def test_anthropic_text_after_results(self):
        a,b=read('anthropic-before'),read('anthropic-equivalent')
        b['messages'][2]['content'][-1]['text']='Changed'
        self.assertEqual(codes(g.compare(a,b,'anthropic')),['BATCH_TEXT_CHANGED'])
    def test_anthropic_bad_order(self):
        b=read('anthropic-before')
        b['messages'][2]['content'].reverse()
        self.invalid(b,'UNSUPPORTED_RESULT_ORDER','anthropic')
    def test_anthropic_error_flag_change(self):
        a,b=read('anthropic-before'),read('anthropic-equivalent')
        b['messages'][2]['content'][0]['is_error']=True
        self.assertEqual(codes(g.compare(a,b,'anthropic')),['BOUND_RESULT_CHANGED'])
    def test_anthropic_unknown_block(self):
        a=read('anthropic-before')
        a['messages'][0]['content']=[{'type':'image'}]
        self.invalid(a,'UNSUPPORTED_CONTENT','anthropic')
    def test_anthropic_absent_result_content(self):
        a,b=read('anthropic-before'),read('anthropic-equivalent')
        del b['messages'][2]['content'][0]['content']
        self.assertEqual(codes(g.compare(a,b,'anthropic')),['BOUND_RESULT_CHANGED'])

    def cli(self,*args):
        return subprocess.run([sys.executable,str(BASE/'checkpoint_guard.py'),*map(str,args)],capture_output=True,text=True,check=False)
    def test_cli_status_pass(self):
        r=self.cli('compare','--json',BASE/'examples/before.json',BASE/'examples/equivalent.json')
        self.assertEqual(r.returncode,0);self.assertEqual(json.loads(r.stdout)['status'],'equivalent')
    def test_cli_status_fail_and_no_payload(self):
        r=self.cli('compare','--json',BASE/'examples/before.json',BASE/'examples/swapped.json')
        self.assertEqual(r.returncode,1)
        self.assertNotIn('rain',r.stdout);self.assertNotIn('clear',r.stdout);self.assertNotIn('north1',r.stdout)
        self.assertEqual(json.loads(r.stdout)['status'],'different')
    def test_cli_invalid(self):
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/'invalid.json';f.write_text('{"messages":[{"role":"user","content":"PRIVATE","content":"SECRET"}]}')
            r=self.cli('check','--json',f)
            self.assertEqual(r.returncode,2)
            self.assertEqual(json.loads(r.stdout)['diagnostics'][0]['code'],'DUPLICATE_JSON_KEY')
            self.assertNotIn('SECRET',r.stdout+r.stderr)
    def test_cli_missing_file(self):
        r=self.cli('check','--json','not-here.json');self.assertEqual(r.returncode,2)
        self.assertEqual(json.loads(r.stdout)['diagnostics'][0]['code'],'READ_FAILED')

if __name__=='__main__':unittest.main()
