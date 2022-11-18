import struct
import socket
import time
import pickle


class Listener:
    def __init__(self, tcp_ip, tcp_port):
        self.tcp_ip = tcp_ip
        self.tcp_port = tcp_port
        self.socket = None
        self.conn   = None
        self.is_open = False
        self.payload_size = struct.calcsize('L')

        self.open_connection()

    def open_connection(self):
        while True:
            try:
                self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                self.socket.bind((self.tcp_ip , self.tcp_port))
                self.socket.listen(1)
                print("[UI => Robot] waiting for connection ...")

                self.conn, _ = self.socket.accept()
                print("[UI => Robot] connected")
                self.is_open = True
                break
            except socket.error as e:
                print("Cannot open socket")
                time.sleep(1)
                continue

    def receive_data(self):
        if not self.is_open:
            self.open_connection()

        data = bytearray()

        while len(data) < self.payload_size:
            data.extend(self.conn.recv(4096))

        packed_msg_size = data[:self.payload_size]
        data = data[self.payload_size:]
        msg_size = struct.unpack('L', packed_msg_size)[0]

        # Retrieve all data based on message size
        while len(data) < msg_size:
            data.extend(self.conn.recv(4096))

        data = data[:msg_size]

        # Extract frame
        image = pickle.loads(data, encoding='bytes')

        return image

    def receive_dict_data(self):
        if not self.is_open:
            self.open_connection()

        data = []
        num_dots = 0

        while True:
            packet = self.conn.recv(4096)
            if not packet:
                break
            
            data += [packet]

            print(f"Recieving dictionary data {'.' * (num_dots % 4) + ' ' * (3 - (num_dots % 4))}", end="\r")
            num_dots += 1

        print("Dictionary data recieved!" + " " * 4)

        data = pickle.loads(b''.join(data), encoding='bytes')
        data = {key.decode('ascii'): val for key, val in data.items()}

        return data
