% definição da classe
\NeedsTeXFormat{LaTeX2e}
\ProvidesClass{UBIReport}[2024/09/11 UBI Report Class]

% definir as línguas da classe
\DeclareOption{en}{\def\UBI@language{english}}
\DeclareOption{pt}{\def\UBI@language{portuguese}}
\DeclareOption*{\PassOptionsToClass{\CurrentOption}{report}}
\ProcessOptions\relax

% Definir tamanho da letra, e formato relatório
\LoadClass[a4paper,twoside,11pt]{report}

% Definir qual é a língua principal (português) e secundária(inglês)
\RequirePackage[main=portuguese,english]{babel}

% Comando para definir a língua
\newcommand{\getLanguage}{\UBI@language}
\ifx\UBI@language\@undefined\renewcommand{\getLanguage}{portuguese}\fi

% Escolher a língua portuguesa
\AtBeginDocument{%
    \ifx\UBI@language\@undefined
        \PackageWarning{UBIReport}{Language not specified. Defaulting to English.}%
        \selectlanguage{portuguese}%
    \else
        \selectlanguage{\UBI@language}%
    \fi
}

% Pacotes

%Imagens
\usepackage{graphicx} 

%Cores específicas
\usepackage[dvipsnames]{xcolor} 

%Índices
\usepackage{tocbibind}
\usepackage{ifthen}

%Personalizar título 
\usepackage{titling} 

%Data e Hora
\usepackage[calc]{datetime2} 

%Formatar o texto
\usepackage{tcolorbox} 
\tcbuselibrary{skins}

%Formatação de imagens(colocar lado a lado)
\usepackage{subcaption} 

%Utilizar comandos específicos 
\usepackage{xparse}

%Ignorar avisos de alguns packages
\usepackage{silence} 

%Edição do fundo do trabalho
\usepackage{eso-pic}

%Ajustar o espaçamento do texto
\usepackage{setspace} 

%Ajustar largura
\usepackage{varwidth}

%Inserir imagens em quadrado com o texto
\usepackage{wrapfig}

%Referências link
\usepackage{hyperref}

%Para tabelas
\usepackage{tabularx}

% Cores
\colorlet{darkred}{red!50!black}
\definecolor{frontpagedark}{HTML}{1c1c1c}

% Margens
\usepackage[
	top=2.5cm, % Margem de cima
	bottom=2.5cm, % Margem de baixo
	left=3.2cm, % Margem da esquerda
	right=3.2cm, % Margem da direita
	footskip=1.6cm, % Rodapé
	headsep=0.75cm, % Cabeçalho
	% showframe % Uncomment to show frames around the margins for debugging
]{geometry}

% Fontes

\usepackage[T1]{fontenc} % Caractéres Internacionais

%Melhorar o ambiente código fonte
\usepackage{fvextra} 

%Aumentar espaçamento
\linespread{1.2}

% Compilação com XeLaTeX e LuaLaTeX
\usepackage{fontspec}
\setmainfont{TeX Gyre Pagella}[LetterSpace=0.7]

% Define a fonte Lato
\newcommand{\latofont}{\fontspec{Lato}}

% Variáveis
%primeiro aluno
\NewDocumentCommand{\firstauthor}{m}{\newcommand{\firstauthorname}{#1}}
\NewDocumentCommand{\firstauthorid}{m}{\newcommand{\firstauthornum}{#1}}

%segundo aluno
\NewDocumentCommand{\secondauthor}{m}{\newcommand{\secondauthorname}{#1}}
\NewDocumentCommand{\secondauthorid}{m}{\newcommand{\secondauthornum}{#1}}

%terceiro aluno
\NewDocumentCommand{\thirdauthor}{m}{\newcommand{\thirdauthorname}{#1}}
\NewDocumentCommand{\thirdauthorid}{m}{\newcommand{\thirdauthornum}{#1}}

%quarto aluno
\NewDocumentCommand{\fourthauthor}{m}{\newcommand{\fourthauthorname}{#1}}
\NewDocumentCommand{\fourthauthorid}{m}{\newcommand{\fourthauthornum}{#1}}

%quinto aluno
\NewDocumentCommand{\fifthauthor}{m}{\newcommand{\fifthauthorname}{#1}}
\NewDocumentCommand{\fifthauthorid}{m}{\newcommand{\fifthauthornum}{#1}}

%professor
\NewDocumentCommand{\firstprofessor}{m}{\newcommand{\fprofname}{#1}}
\NewDocumentCommand{\firstprofessormail}{m}{\newcommand{\fprofmail}{#1}}
\NewDocumentCommand{\firstprofessortitle}{m}{\newcommand{\fproftitle}{#1}}

% Info Universidade
\NewDocumentCommand{\university}{m}{\newcommand{\univname}{#1}}
\NewDocumentCommand{\school}{m}{\newcommand{\schoolname}{#1}}
\NewDocumentCommand{\department}{m}{\newcommand{\departmentname}{#1}}
\NewDocumentCommand{\degree}{m}{\newcommand{\degname}{#1}}
\NewDocumentCommand{\course}{m}{\newcommand{\coursename}{#1}}

% Ajustar a altura da área de texto
\addtolength{\textheight}{-20pt}
\setlength{\headheight}{20pt}

% Cabeçalho e Rodapé

\usepackage{fancyhdr} %Costomização

\usepackage[bottom, hang]{footmisc} % Formatação notas de Rodapé

\pagestyle{fancy} \fancyhf{} %Estilo da página
\renewcommand{\headrulewidth}{.3pt}
\setlength{\footnotemargin}{6pt} % Espaço das notas de Rodapé

%Personalização dos cabeçalhos dos capítulos
\renewcommand{\chaptermark}[1]{\markboth{\textit{\thechapter. #1}}{}}
\renewcommand{\sectionmark}[1]{\markright{\textit{\thesection. #1}}}

%Numeração de página e configuração de capítulos
\fancyhead[OLH]{
    \ifnum\value{section}=0\leftmark
    \else\rightmark
    \fi
\vspace{3pt}} % Nome da secção
\fancyhead[ERH]{\leftmark\vspace{3pt}} % Nome do capítulo
\fancyhead[ORH,ELH]{\thepage\vspace{3pt}} % Numeração de páginas

% Número de página em cima quando começa um novo capítulo
\fancypagestyle{plain}{%
  \fancyhf{}%
  \renewcommand{\headrulewidth}{0pt}%
  \fancyfoot[ORF,ELF]{\thepage\vspace{3pt}}%
}

\usepackage{hyperref}
% Capítulos e secções
\usepackage{titlesec} %Personalizar títulos de secções
\titleformat{\chapter}[display] % Estilo do título do capítulo
{\flushright\normalsize\huge\color{black}}%
{\flushright\normalsize%
{\fontsize{25}{25}\selectfont\hspace*{-1em}\rule[-2pt]{.1pt}{30pt}\hspace{0.5em}\raisebox{4.5pt}{\thechapter}}}%
{10pt}%
{\addfontfeature{LetterSpace=6}\huge\scshape}%

% Listas
\usepackage{enumitem} % Costumizar
\setlist{noitemsep} % Costumizar espaços entre os items e entre texto e lista

% Primeira letra do texto em maiúscula
\addto\extrasenglish{\def\figureautorefname{Figure}}
\addto\extrasenglish{\def\chapterautorefname{Chapter}}


% Costumzar hiperligações os índices e as suas cores
\hypersetup{
	colorlinks=true,
	urlcolor=black, 
	linkcolor=darkred,
	citecolor=darkred, 
}

% Capítulos e secções
\usepackage{titlesec} %Personalizar títulos de secções
\titleformat{\chapter}[display] % Estilo do título do capítulo
{\flushright\normalsize\huge\color{black}}%
{\flushright\normalsize%
{\fontsize{25}{25}\selectfont\hspace*{-1em}\rule[-2pt]{.1pt}{30pt}\hspace{0.5em}\raisebox{4.5pt}{\thechapter}}}%
{10pt}%
{\addfontfeature{LetterSpace=6}\huge\scshape}%


% Páginas em branco
\newcommand\blankpage{
    \clearpage
    \thispagestyle{empty}%
    \addtocounter{page}{1}%
    \vspace*{\fill}
    \begin{center}
        \ifthenelse{\equal{\getLanguage}{portuguese}}{%
            \textcolor{gray!50}{\textit{Página intencionalmente deixada em branco.}}
        }{%
            \textcolor{gray!50}{\textit{This page intentionally left blank.}}
        }
    \end{center}
    \vspace*{\fill}
    \clearpage
}

% Personalização das páginas em branco
\newcommand{\plainblankpage}{\thispagestyle{plain}\blankpage}

% destacar texto numa caixa estilizada
\newenvironment{importantbox}{%
  \begin{tcolorbox}[colback=gray!20, colframe=gray!50, arc=5pt, boxrule=1pt, left=15pt, right=15pt, top=10pt, bottom=10pt]%
  \small
}{%
  \end{tcolorbox}%
}


% Cria um abiente para formatar códigos de fonte
\usepackage[newfloat]{minted}
\newenvironment{code}{\captionsetup{type=listing}}{}
    \SetupFloatingEnvironment{listing}{name=Listagem}
    \SetupFloatingEnvironment{listing}{name=Listing}
\captionsetup[listing]{skip=-7pt}

\newenvironment{longlisting}{\captionsetup{type=listing}}

% Definir o pacote minted para formatar o ambiente
\setminted{
    frame=lines,
    framesep=2mm,
    baselinestretch=1.2,
    fontsize=\footnotesize,
    linenos,
    tabsize=4,
    breaklines=true,
    breakanywhere=true
}


