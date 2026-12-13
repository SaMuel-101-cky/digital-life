import json
import unittest
from eval.e2e.e2e_suite import HERE, plan, report_row


class SuiteTest(unittest.TestCase):
    def setUp(self):
        self.config = json.loads((HERE/"e2e_cases.json").read_text(encoding="utf-8-sig"))

    def test_matrix(self):
        self.config["selected_tts"]="cosyvoice"
        for i in range(1,8):
            c, jobs = plan(f"E2E-0{i}", self.config, "chat", "both", 2)
            self.assertEqual(c["emotion"],"off" if i==1 else "emotion2vec")
            self.assertEqual(jobs,[("long",210,5),("interrupt-01",60,2),("interrupt-02",60,2)])

    def test_echo_and_override(self):
        self.config["E2E-02"]["model"]="musetalk"
        c,jobs=plan("E2E-02",self.config,"echo","long",0)
        self.assertEqual((c["emotion"],c["model"],len(jobs)),("off","musetalk",1))

    def test_no_fake_zero_or_sum(self):
        row=report_row("long",{"status":"completed","client_metrics":{"metrics":[{"llm_first_text_s":1,"tts_first_server_audio_s":3,"server_video_s":4}]}})
        self.assertEqual(row["server_video_s"],4)
        self.assertIsNone(row["recovery_audio_s"])
        self.assertIsNone(report_row("interrupt-01",{"status":"failed"})["server_video_s"])
    def test_selection(self):
        with self.assertRaisesRegex(ValueError,"selected_tts"):
            plan("E2E-05",self.config,"chat","long",0)
        for tts, source in [("cosyvoice","03"),("gpt-sovits","04"),("openvoice","07")]:
            self.config["selected_tts"]=tts
            a=plan("E2E-"+source,self.config,"chat","long",0)[0]
            for i in ("05","06"):
                b=plan("E2E-"+i,self.config,"chat","long",0)[0]
                for k in ("tts","tts_server","ref_file","ref_text_file"):
                    self.assertEqual(a.get(k),b.get(k))
                self.assertEqual(b["baseline"],"E2E-"+source)

    def test_av_is_mean_of_request_maxima(self):
        m = [{"client_first_non_silent_audio_s":x,"client_first_reply_video_frame_s":y}
             for x,y in [(1,4),(6,2)]]
        def result():
            return report_row("long",{"client_metrics":{"metrics":m}})["client_av_ready_s"]
        self.assertEqual(result(),5)
        m[0]["client_first_non_silent_audio_s"]=None
        self.assertIsNone(result())
