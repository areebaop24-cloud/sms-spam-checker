"""Put the trained model into the web page (index.html)."""
page = open("page_template.html", encoding="utf-8").read()
model = open("model.json", encoding="utf-8").read().replace("</", "<\\/")
open("index.html", "w", encoding="utf-8").write(page.replace("/*MODEL*/null", model))
print("Saved index.html")
