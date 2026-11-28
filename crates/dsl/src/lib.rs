use std::collections::HashMap;

#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Int(i64),
    Bool(bool),
    Str(String),
}

#[derive(Debug, Clone, PartialEq)]
pub enum Decision {
    Route { target: String },
    Deny { reason: String },
}

#[derive(Debug, Clone, PartialEq)]
pub enum Token {
    Let,
    If,
    Then,
    Else,
    End,
    Route,
    Deny,
    And,
    Or,
    EqEq,
    Gt,
    Lt,
    Eq,
    LParen,
    RParen,
    Ident(String),
    Int(i64),
    Str(String),
    Bool(bool),
    Eof,
}




