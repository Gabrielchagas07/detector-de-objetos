from moviepy import VideoFileClip
from ultralytics import YOLO
from flask import Flask, render_template, request
import os
import cv2
import shutil

app = Flask(__name__)

upload_folder = os.path.join("static", "uploads")
resultado_folder = os.path.join("static", "resultados")

os.makedirs(upload_folder, exist_ok=True)
os.makedirs(resultado_folder, exist_ok=True)

app.config["UPLOAD_FOLDER"] = upload_folder
app.config["RESULTADO_FOLDER"] = resultado_folder

modelo = YOLO("yolov8l.pt")


@app.route("/", methods=["GET", "POST"])
def index():

    imagem_original = None
    imagem_resultado = None
    video_resultado = None

    if request.method == "POST":

        arquivo = request.files.get("arquivo")

        if arquivo and arquivo.filename:

            nome_arquivo = arquivo.filename

            caminho_arquivo = os.path.join(
                app.config["UPLOAD_FOLDER"],
                nome_arquivo
            )

            arquivo.save(caminho_arquivo)

            _, extensao = os.path.splitext(nome_arquivo)
            extensao = extensao.lower()

            extensoes_imagem = [
                ".jpg",
                ".jpeg",
                ".png",
                ".webp"
            ]

            extensoes_video = [
                ".mp4",
                ".avi",
                ".mov",
                ".mkv"
            ]

            # IMAGEM
            if extensao in extensoes_imagem:

                resultados = modelo.predict(
                    source=caminho_arquivo,
                    conf=0.25
                )

                imagem_com_caixas = resultados[0].plot()

                caminho_resultado = os.path.join(
                    app.config["RESULTADO_FOLDER"],
                    nome_arquivo
                )

                cv2.imwrite(
                    caminho_resultado,
                    imagem_com_caixas
                )

                imagem_original = f"/static/uploads/{nome_arquivo}"
                imagem_resultado = f"/static/resultados/{nome_arquivo}"

            # VIDEO
           # VIDEO
            elif extensao in extensoes_video:

                resultados = modelo.predict(
                    source=caminho_arquivo,
                    save=True,
                    conf=0.5
                )

                pasta_saida = resultados[0].save_dir

                print("SAVE_DIR:", pasta_saida)
                print("ARQUIVOS ENCONTRADOS:")
                print(os.listdir(pasta_saida))

                video_processado = None
                nome_video_saida = None

                for arquivo_saida in os.listdir(pasta_saida):

                    if arquivo_saida.lower().endswith(
                        (".mp4", ".avi", ".mov", ".mkv")
                    ):

                        video_processado = os.path.join(
                            pasta_saida,
                            arquivo_saida
                        )

                        nome_video_saida = arquivo_saida
                        break

                if video_processado is None:
                    return "Nenhum vídeo processado foi encontrado."

                # Converte para MP4
                nome_mp4 = os.path.splitext(nome_video_saida)[0] + ".mp4"

                caminho_mp4 = os.path.join(
                    app.config["RESULTADO_FOLDER"],
                    nome_mp4
                )

                clip = VideoFileClip(video_processado)

                clip.write_videofile(
                    caminho_mp4,
                    codec="libx264",
                    audio_codec="aac"
                )

                clip.close()

                video_resultado = (
                    f"/static/resultados/{nome_mp4}"
                )

    return render_template(
        "index.html",
        imagem_original=imagem_original,
        imagem_resultado=imagem_resultado,
        video_resultado=video_resultado
    )


if __name__ == "__main__":
    app.run(debug=True)