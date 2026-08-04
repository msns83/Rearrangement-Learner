OBJECTS = {
	0: {"name": "fork", "color": "#C2C1B9", "category": "cat1", "size": (19, 19)},
	1: {"name": "spoon", "color": "#C2C1B9", "category": "cat1", "size": (19, 19)},
	2: {"name": "knife", "color": "#C2C1B9", "category": "cat1", "size": (19, 19)},
	3: {"name": "apple", "color": "#E5867D", "category": "cat2", "size": (9, 9)},
	4: {"name": "pear", "color": "#A6E796", "category": "cat2", "size": (7, 7)},
	5: {"name": "banana", "color": "#F7EF5E", "category": "cat2", "size": (17, 17)},
	6: {"name": "paper-cup", "color": "#5BD8EB", "category": "cat3", "size": (9, 9)},
	7: {"name": "mug", "color": "#38ABF2", "category": "cat3", "size": (13, 13)},
	8: {"name": "bowl", "color": "#0B8895", "category": "cat3", "size": (13, 13)},
	9: {"name": "basket", "color": "#F3904A", "category": "cat4", "size": (25, 25)},
	10: {"name": "box", "color": "#88690C", "category": "cat4", "size": (23, 23)},
	11: {"name": "pot", "color": "#075784", "category": "cat4", "size": (27, 27)}
}

CATEGORY_STABILITY = {
	'cat1': ['cat3', 'cat4'],
	'cat2': ['cat4'],
	'cat3': ['cat4'],
	'cat4': []
}

class Indices:
	LABEL = slice(0, 1)
	SIZE = slice(1, 3)
	COORD = slice(3, 5)
	RELATION = slice(5, None)