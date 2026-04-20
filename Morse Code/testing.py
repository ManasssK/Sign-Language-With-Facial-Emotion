# Define a dictionary that maps letters and numbers to Morse code
morse_code_dict = {
    'A': '.-', 'B': '-...', 'C': '-.-.', 'D': '-..', 'E': '.', 'F': '..-.', 'G': '--.', 'H': '....',
    'I': '..', 'J': '.---', 'K': '-.-', 'L': '.-..', 'M': '--', 'N': '-.', 'O': '---', 'P': '.--.',
    'Q': '--.-', 'R': '.-.', 'S': '...', 'T': '-', 'U': '..-', 'V': '...-', 'W': '.--', 'X': '-..-',
    'Y': '-.--', 'Z': '--..',
    '1': '.----', '2': '..---', '3': '...--', '4': '....-', '5': '.....', '6': '-....', '7': '--...',
    '8': '---..', '9': '----.', '0': '-----',
    ' ': '/'  # Using slash to represent word spaces (standard in Morse)
}

# Also create a reverse dictionary for decoding
morse_to_text_dict = {value: key for key, value in morse_code_dict.items()}
morse_to_text_dict['/'] = ' '  # Add the word separator

def text_to_morse_code(text):
    """Convert text to Morse code."""
    # Convert the text to uppercase to handle both uppercase and lowercase characters
    text = text.upper()
    
    morse_code = []
    
    for char in text:
        if char in morse_code_dict:
            morse_code.append(morse_code_dict[char])
        else:
            # Skip characters not in the dictionary
            continue
    
    return ' '.join(morse_code)

def morse_to_text(morse_code):
    """Convert Morse code back to text."""
    # Split the Morse code by spaces
    morse_chars = morse_code.split(' ')
    
    text = []
    
    for morse_char in morse_chars:
        if morse_char in morse_to_text_dict:
            text.append(morse_to_text_dict[morse_char])
        elif morse_char == '':
            # Handle multiple spaces
            continue
    
    return ''.join(text)

def main():
    """Main function to run the Morse code converter."""
    print("==== Morse Code Converter ====")
    print("1. Text to Morse Code")
    print("2. Morse Code to Text")
    
    choice = input("Enter your choice (1 or 2): ")
    
    if choice == '1':
        input_text = input("\nEnter the text you want to convert to Morse code: ")
        morse_code_result = text_to_morse_code(input_text)
        
        print("\nMorse Code:")
        print(morse_code_result)
        
        # Play the Morse code (optional feature, commented out)
        # play_morse = input("\nWould you like to hear the Morse code? (y/n): ")
        # if play_morse.lower() == 'y':
        #     play_morse_code(morse_code_result)
        
    elif choice == '2':
        input_morse = input("\nEnter the Morse code (use spaces between characters and '/' between words): ")
        text_result = morse_to_text(input_morse)
        
        print("\nDecoded Text:")
        print(text_result)
        
    else:
        print("Invalid choice. Please run the program again and select 1 or 2.")

# Run the main function if the script is executed directly
if __name__ == "__main__":
    main()