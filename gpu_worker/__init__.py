"""Remote GPU worker for SightWatch's heavy AI models (vandalism and smoking).

  server.py, run.py   run on the GPU machine (Google Colab, see SightWatch_GPU_Worker.ipynb)
  client.py           runs inside SightWatch and sends the worker frames
  protocol.py         the wire format both sides share
  pack.py             builds the zip the Colab notebook runs

Nothing is imported here, so SightWatch can use the client without the server's dependencies.
"""
