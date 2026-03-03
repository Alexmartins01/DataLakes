from faker import Faker
import random

fake = Faker("pt_PT")

poluentes = ["CO2", "CH4", "N2O", "PM10", "PM10", "PM2.5", "VOCs", "NOX", "SO2", "NH3", "SOx", "NOx", "BC", "OC"]
locais = ["centro da cidade", "zona industrial", "perto da escola", "avenida principal"]
expressoes = [
    "o ar está irrespirável",
    "nota-se muito fumo no ar",
    "a qualidade do ar está péssima",
    "há um cheiro intenso a fumo",
    "a visibilidade está reduzida devido à poluição",
    "a qualidade do ar está boa",
    "não se sente cheiro a fumo",
    "a visibilidade está boa e o ar parece limpo",
    "o ar está fresco e agradável",
    "chove imenso",
    "o tempo está ótimo para um passeio ao ar livre",
    "o clima está perfeito para atividades ao ar livre",
    "o dia está ensolarado e agradável"
]

comentario = f"No {random.choice(locais)}, {random.choice(expressoes)}. Níveis elevados de {random.choice(poluentes)}."
print(comentario)