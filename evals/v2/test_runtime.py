import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock, patch

from src.v2 import corpus, economy, engine, local


class TestOffline(unittest.TestCase):
    def test_country_names(self):
        self.assertEqual(economy.countries("Jepang dan Tiongkok"),["JPN","CHN"])
        self.assertEqual(economy.countries("imports as a share of GDP for India"),["IND"])
        self.assertEqual(economy.countries("Amerika Serikat dengan Korea Selatan"),["USA","KOR"])
        with self.assertRaises(ValueError):
            economy.countries("unknown","Atlantis")
        with self.assertRaises(ValueError):
            economy.countries("Indonesia, Brasil, Tiongkok")

    def test_treaty_identifiers(self):
        rows=economy.agreements(["KOR","USA"])
        self.assertEqual([r["id"] for r in rows if r["id"].startswith("DTA")],["DTA-211"])
        self.assertIn("2012-03-15",rows[0]["body"])
        self.assertFalse(any("hong kong" in r["title"].lower() for r in economy.agreements(["IDN","CHN"])))
        self.assertEqual(len([r for r in economy.agreements(["IDN","JPN"]) if r["source"]=="World Bank DTA"]),3)

    def test_metadata(self):
        self.assertEqual(corpus.metadata("G/TBT/N/EU/542/Add.1 31 July 2019", "old", "key"),("G/TBT/N/EU/542/Add.1",2019))
        self.assertEqual(corpus.metadata("G/TBT/N/USA/2027 2 August 2023","old","key")[1],2023)
        self.assertEqual(corpus.metadata("G/SG/Q1/BRA/3 15May1997 ORGANIZATION(97-2029)","old","key")[1],1997)
        self.assertEqual(corpus.metadata("WORLD TRADE ORGANIZATIONG/AG/NG/W/62 30 November 2000", "G/A", "key"), ("G/AG/NG/W/62", 2000))
        self.assertIsNone(corpus.metadata("G/TBT/N/USA/2027","old","key")[1])

    def test_strict(self):
        for invalid in ({},{"a":True},{"a":"false"},{"a":"entailment","b":"extra"}):
            with self.assertRaises(ValueError):
                local.check(invalid,local.schema(a=["entailment"]))
        self.assertFalse(engine.verify([],{},None,False)["passed"])
        llm=Mock()
        llm.ask.return_value={}
        docs={"a":{"title":"T","section":"1","body":"rules"}}
        self.assertFalse(engine.verify([("rules","a")],docs,llm,False)["passed"])

    def test_citations(self):
        model=Mock()
        docs={"s":{"title":"test","section":"law","source":"tota",
                   "body":"Notwithstanding paragraph 1, the law does notexceed 200 dollars or a higher amount."}}
        audit=engine.verify([("klaim","t"),("aturan","s"),("kecuali kurang dari 200","s"),
                            ("kecuali maksimal 200 atau lebih tinggi 500","s")],docs,model,False)
        self.assertEqual(audit["labels"],["missing","exception_missing","exception_missing","unsupported_number"])
        model.ask.assert_not_called()

    def test_snapshot(self):
        with tempfile.TemporaryDirectory() as temp,patch.object(economy,"SNAPS",Path(temp)):
            self.assertFalse(economy.macro("IDN"))
            path=Path(temp)/"IDN-20261229.json"
            path.write_text(json.dumps({"iso":"IDN","indicators":{"NY.GDP.MKTP.KD.ZG":[[2023,4.1],[2024,5.1]]}}))
            self.assertIn("4.1000",economy.macro("IDN",2023)[0]["body"])
            self.assertIn("5.1000",economy.macro("IDN")[0]["body"])
            self.assertFalse(economy.macro("IDN",2022))

    def test_index(self):
        self.assertTrue(corpus.ready())
        with closing(sqlite3.connect(corpus.INDEX.as_uri()+"?mode=ro",uri=True)) as db:
            self.assertEqual(db.execute("select count(*) from docs").fetchone()[0],84334)
        rows=corpus.search("tota","rules of origin",countries=["IDN","JPN"])
        self.assertTrue(rows)
        self.assertTrue(all({"IDN","JPN"}.issubset(r["parties"].split(",")) for r in rows))

    @patch("socket.socket.connect",side_effect=AssertionError("external connection"))
    def test_evidence_only(self,connect):
        r=engine.analyze("Anti-dumping on steel in South Korea and the United States",mode="evidence",use_neural=False)
        self.assertEqual(len(r["trace"]),9)
        self.assertTrue(any("Trade Remedies" in x["section"] for x in r["evidence"]))
        self.assertFalse(r["audit"]["passed"])
        connect.assert_not_called()

    def test_full_pipeline_with_invalid_claim(self):
        llm=Mock(paths={})
        llm.ask.side_effect=[{"policy_category":"TPR"},{"category":"RTA","search":"rules of origin"},
                             {"fact1":"Berlaku 2034","ref1":"DTA-139","fact2":"Berlaku 2008","ref2":"DTA-139",
                              "action":"Leaked action"},{"c1":"entailment"}]
        r=engine.analyze("Perjanjian asal barang Indonesia Jepang",llm=llm,use_neural=False)
        self.assertIn("TPR",r["trace"][2]["categories"])
        self.assertIn("RTA",r["trace"][2]["categories"])
        self.assertEqual(r["audit"]["supported"],1)
        self.assertNotIn("Berlaku 2034",r["brief"])
        self.assertNotIn("Leaked action",r["brief"])

    def test_date_response(self):
        r=engine.analyze("Kapan perjanjian Korea Selatan dan AS berlaku?",mode="evidence",use_neural=False)
        self.assertIn("barang sejak 2012-03-15, jasa sejak 2012-03-15",r["brief"])
        self.assertNotIn("barang sejak 2023",r["brief"])

    def test_no_treaty_notice(self):
        r=engine.analyze("Subsidi perdagangan Amerika Serikat dan Tiongkok",mode="evidence",use_neural=False)
        self.assertTrue(any("ToTA" in w for w in r["warnings"]))
        self.assertFalse(any(d["source"]=="tota" for d in r["evidence"]))

    def test_streamlit(self):
        from streamlit.testing.v1 import AppTest
        app=AppTest.from_file(str(corpus.ROOT/"app/geoecon_v2.py"),default_timeout=30).run()
        app.button(key="starter_0").click().run()
        app.radio(key="mode_radio").set_value("Bukti saja")
        app.checkbox(key="extra_neural_cb").set_value(False).run()
        app.button(key="geoecon_send_btn").click().run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        self.assertEqual(app.session_state["report_v2"]["category"],"RTA")
        app.button(key="nav_v2_eval").click().run()
        self.assertFalse(app.exception)
        app.button(key="nav_v2_diag").click().run()
        self.assertFalse(app.exception)


if __name__=="__main__":
    unittest.main()
