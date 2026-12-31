import io, json
from PIL import Image
from app import app
from training.train import main
from inference.predictor import Predictor

def test_pipeline(tmp_path):  # synthetic colours: checks plumbing, says nothing about accuracy
    for c,col in (("A",200),("B",40)):
        d = tmp_path/"raw"/c; d.mkdir(parents=True)
        for i in range(8): Image.new("RGB",(64,64),(col,i*9,90)).save(d/f"{i}.png")
    main(["--data",str(tmp_path/"raw"),"--out",str(tmp_path/"m"),"--epochs","1","--no-pretrained"])
    assert Predictor(tmp_path/"m").predict(Image.new("RGB",(64,64)))["label"] in "AB"

def test_routes(tmp_path):
    app.config["DB"] = str(tmp_path/"t.db"); c = app.test_client()
    assert c.get("/").status_code == 200
    assert c.post("/api/predict", data={"image":(io.BytesIO(b"x"),"x.jpg")}).status_code == 400
    assert c.post("/api/confirm", json={"label":"A","confidence":.9,"ms":5}).status_code == 200
    assert c.get("/api/stats").json["total"] == 1
