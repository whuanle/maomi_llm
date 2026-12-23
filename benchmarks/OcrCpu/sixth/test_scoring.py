"""Fast unit tests for scoring and deterministic selection. No model imports."""
import json
from pathlib import Path
import tempfile
import unittest
from bench import read,subset
from report import detect,quality,signature

class ScoringTests(unittest.TestCase):
    def test_text_is_micro_averaged(self):
        truth={'a':{'text':'Ａb c'},'b':{'text':'中'}}
        q=quality(truth,[dict(id='a',text='abC'),dict(id='b',text='')])
        self.assertEqual((q['chars'],q['empty'],q['exact']),(5,1,0))
        self.assertEqual(q['norm_cer'],25)
        self.assertEqual(q['norm_exact'],50)

    def test_duplicate_prediction_ignore_and_missing_annotation(self):
        truth={'a':dict(boxes=[dict(box=[0,0,10,10],text='test'),dict(box=[21,0,31,10],ignore=True)]),
               'b':dict(annotation_available=False)}
        def box(x,text):return dict(x=x,y=0,width=10,height=10,text=text)
        q=detect(truth,[dict(id='a',boxes=[box(0,'test'),box(0,'test'),box(16,'#')]),
                        dict(id='b',boxes=[box(40,'bad')])])
        self.assertEqual([q[k] for k in ('images','gt','pred','matched','excluded')],[1,1,2,1,1])
        self.assertAlmostEqual(q['f1'],200/3)
        self.assertEqual(q['exact_spot_f1'],q['f1'])

    def test_threshold_and_text_error(self):
        truth={'a':dict(boxes=[dict(box=[0,0,20,10],text='test')])}
        q=detect(truth,[dict(id='a',boxes=[dict(x=0,y=0,width=10,height=10,text='Test')])])
        self.assertEqual((q['f1'],q['exact_spot_f1']),(100,0))

    def test_signature_tracks_order_not_float_noise(self):
        box=dict(x=1,y=0,width=2,height=3,text='a')
        b=dict(box,text='b')
        self.assertEqual(signature(dict(boxes=[box])),signature(dict(boxes=[dict(box,score=0.99)])))
        self.assertNotEqual(signature(dict(boxes=[box,b])),signature(dict(boxes=[b,box])))

    def test_subset_ignores_ground_truth_and_input_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'all.jsonl'
            dest=Path(tmp)/'selected.jsonl'
            rows=[dict(id=str(i),path=f'{i}.png',split='warm' if not i else 'test') for i in range(16)]
            def run(items):
                p.write_text(''.join(json.dumps(x)+'\n' for x in items))
                subset(p,dest,6)
                result=read(dest)
                self.assertEqual(result[0]['split'],'warm')
                self.assertEqual(len(result),7)
                return [x['id'] for x in result]
            self.assertEqual(run(rows),run([dict(x,text='different') for x in rows[::-1]]))

if __name__=='__main__':unittest.main()
